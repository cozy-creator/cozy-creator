import fs from "node:fs"
import path from "node:path"
import { deflateSync } from "node:zlib"

export const DEFAULT_UI4_VLM_TOOL = "qwen4/ask"
export const DEFAULT_UI4_VLM_MIN_SCORE = 6
export const DEFAULT_UI4_VLM_MAX_NEG_SCORE = 3
export const DEFAULT_NEGATIVE_CONTROL_PROMPT =
  "A bright white polar bear walking across an arctic glacier in broad daylight"
export const VLM_JUDGE_SYSTEM_PROMPT =
  "You are a strict visual content verifier for an automated video-generation end-to-end test. " +
  "Judge ONLY what is visibly depicted in the supplied image(s). Never assume unseen elements. " +
  "Return ONLY a JSON object with keys: matches_subject (boolean), score_0_10 (number 0-10), " +
  "observed_subject (concise plain description of what is visibly shown), and rationale (1-2 sentences)."
export const VLM_VERDICT_JSON_SCHEMA = {
  type: "object",
  properties: { matches_subject: { type: "boolean" }, score_0_10: { type: "number" }, observed_subject: { type: "string" }, rationale: { type: "string" } },
  required: ["matches_subject", "score_0_10", "observed_subject", "rationale"],
  additionalProperties: false,
} as const

export interface VlmPromptTurn { text: string; images: string[]; videos?: string[] }
export interface CozyRunVlmAskPayload {
  prompts: Array<{ text: string; images: string[]; videos: string[] }>
  system: string; thinking: false; max_tokens: number; temperature: number; seed: number
  schema: typeof VLM_VERDICT_JSON_SCHEMA
}
export interface VlmVerdict { matches_subject: boolean; score_0_10: number; observed_subject: string; rationale: string }
export interface VlmPositiveVerdictRecord extends VlmVerdict { vlm_tool: string; images_sent: string[] }
export interface VlmVisualContentReceipt {
  backend: "cozy_run" | "openai_http"; vlm_tool: string; machine: string | null; vlm_url: string | null
  min_positive_score: number; max_negative_score: number; target_prompt: string
  positive_shot: VlmPositiveVerdictRecord; positive_cut: VlmPositiveVerdictRecord
  negative_control: {
    negative_prompt: string; negative_image_path: string; negative_prompt_images_sent: string[]
    negative_image_verdict: VlmVerdict; negative_prompt_verdict: VlmVerdict; control_rejected: boolean
  }
}
export interface VlmJudgeConfig {
  vlmTool?: string; vlmUrl?: string | null; vlmModel?: string | null; vlmApiKey?: string | null
  minPositiveScore?: number; maxNegativeScore?: number; negativePrompt?: string; seed?: number; maxTokens?: number
}
export type VlmFetchFn = (url: string, init: { method: string; headers: Record<string, string>; body: string }) => Promise<{ ok: boolean; status: number; text(): Promise<string> }>
export interface RunVlmVisualJudgeParams {
  machine: string; projectDir: string; evidenceDir: string; targetPrompt: string
  shotImagePaths: string[]; cutImagePaths: string[]
  runCozyCli: (args: string[], cwd: string) => string; fetchFn?: VlmFetchFn; config?: VlmJudgeConfig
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

export function validateCozyCliToken(label: string, value: string): string {
  const s = value.trim()
  if (!s) throw new Error(`${label} must not be empty`)
  if (s.startsWith("-")) throw new Error(`${label} must not start with "-": ${JSON.stringify(s)}`)
  if (/[\s\x00-\x1f\x7f]/.test(s)) throw new Error(`${label} must not contain whitespace or control chars: ${JSON.stringify(s)}`)
  return s
}

/** Build the verified `qwen4/ask` & `qwen3.6/ask` batched JSON payload (`AskInput` in cozy-model-catalog). */
export function buildCozyRunVlmAskPayload(
  turns: VlmPromptTurn[],
  opts?: { system?: string; maxTokens?: number; temperature?: number; seed?: number },
): CozyRunVlmAskPayload {
  if (!turns.length || turns.length > 64) throw new Error(`qwen4/ask batched prompts must contain 1..=64 items (got ${turns.length})`)
  const prompts = turns.map((turn, idx) => {
    const text = turn.text.trim()
    if (!text) throw new Error(`VLM prompt[${idx}].text must not be empty`)
    if (!turn.images.length || turn.images.length > 16) throw new Error(`VLM prompt[${idx}].images must contain 1..=16 paths (got ${turn.images.length})`)
    const videos = turn.videos ?? []
    if (videos.length > 16) throw new Error(`VLM prompt[${idx}].videos exceeds max 16 (got ${videos.length})`)
    return { text, images: turn.images, videos }
  })
  const maxTokens = typeof opts?.maxTokens === "number" && Number.isFinite(opts.maxTokens) ? opts.maxTokens : 384
  const temp = typeof opts?.temperature === "number" && Number.isFinite(opts.temperature) ? opts.temperature : 0
  const seed = typeof opts?.seed === "number" && Number.isFinite(opts.seed) ? opts.seed : 0
  return {
    prompts, system: opts?.system ?? VLM_JUDGE_SYSTEM_PROMPT, thinking: false,
    max_tokens: Math.max(1, Math.min(32768, Math.trunc(maxTokens))),
    temperature: Math.max(0, Math.min(2, temp)),
    seed: Math.max(0, Math.min(9_007_199_254_740_991, Math.trunc(seed))),
    schema: VLM_VERDICT_JSON_SCHEMA,
  }
}

export function buildCozyRunVlmArgs(vlmTool: string, requestPath: string, machine: string): string[] {
  const req = requestPath.trim()
  if (!req) throw new Error("VLM requestPath must not be empty")
  const args = ["run", validateCozyCliToken("COZY_UI4_VLM_TOOL", vlmTool), "--input", req, "--json", "-y"]
  if (machine.trim()) args.push("--on", validateCozyCliToken("machine", machine))
  return args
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

/** Parse `texts` from `cozy run <vlm-tool> --json` NDJSON (or standalone JSON), enforcing exact count parity. */
export function parseCozyRunAskTexts(stdout: string, expectedCount: number): string[] {
  const asStrings = (v: unknown): string[] | null => (Array.isArray(v) && v.every((x) => typeof x === "string") ? (v as string[]) : null)
  const pickTexts = (...objs: Array<Record<string, unknown> | undefined>): string[] | null => {
    for (const o of objs) { const list = asStrings(o?.texts); if (list) return list }
    if (expectedCount === 1) for (const o of objs) if (typeof o?.text === "string") return [o.text]
    return null
  }
  const inspect = (raw: string): { kind: "texts"; texts: string[] } | { kind: "error"; message: string } | null => {
    let parsed: unknown
    try { parsed = JSON.parse(raw) } catch { return null }
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null
    const val = parsed as Record<string, unknown>, run = val.run as Record<string, unknown> | undefined
    const runRes = run?.result as Record<string, unknown> | undefined, runOut = run?.output as Record<string, unknown> | undefined
    if (typeof val.type === "string") {
      if (val.type === "run.failed" || val.type === "run.canceled") {
        const r = run?.reason as Record<string, unknown> | undefined
        return { kind: "error", message: (typeof r?.message === "string" && r.message) || (typeof r?.code === "string" && r.code) || `cozy run ended with ${val.type}` }
      }
      if (val.type === "run.completed") {
        const found = pickTexts(runRes, runOut)
        if (found) return { kind: "texts", texts: found }
      }
      return null
    }
    const errObj = val.error as Record<string, unknown> | undefined
    if (typeof errObj?.message === "string") return { kind: "error", message: errObj.message }
    const found = pickTexts(runRes, val.result as Record<string, unknown> | undefined, val.output as Record<string, unknown> | undefined, val)
    return found ? { kind: "texts", texts: found } : null
  }
  let texts: string[] | null = null, failureReason: string | null = null
  for (const raw of stdout.split(/\r?\n/).map((l) => l.trim()).filter((l) => l.startsWith("{"))) {
    const res = inspect(raw)
    if (res?.kind === "error") { texts = null; failureReason = res.message } else if (res) texts = res.texts
  }
  if (texts === null && failureReason === null) {
    const res = inspect(stdout.trim())
    if (res?.kind === "error") failureReason = res.message; else if (res) texts = res.texts
  }
  if (failureReason !== null) throw new Error(`cozy run VLM failed: ${failureReason}`)
  if (texts === null) throw new Error(`cozy run VLM output missing result.texts (expected ${expectedCount}): ${stdout.trim().slice(0, 300)}`)
  if (texts.length !== expectedCount) throw new Error(`cozy run VLM returned ${texts.length} text(s), expected ${expectedCount}`)
  return texts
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
  minPositiveScore?: number; maxNegativeScore?: number
}): void {
  const minPos = params.minPositiveScore ?? DEFAULT_UI4_VLM_MIN_SCORE, maxNeg = params.maxNegativeScore ?? DEFAULT_UI4_VLM_MAX_NEG_SCORE
  const checkNeg = (label: string, v: VlmVerdict) => {
    if (v.matches_subject || v.score_0_10 > maxNeg) {
      throw new Error(`VLM negative control FAILED (${label} was NOT rejected — rubber-stamp judge!): matches_subject=${v.matches_subject}, score_0_10=${v.score_0_10} (required <= ${maxNeg}), observed=${JSON.stringify(v.observed_subject)}, rationale=${JSON.stringify(v.rationale)}`)
    }
  }
  const checkPos = (label: string, v: VlmVerdict) => {
    if (!v.matches_subject || v.score_0_10 < minPos) {
      throw new Error(`VLM visual content check FAILED for ${label}: matches_subject=${v.matches_subject}, score_0_10=${v.score_0_10} (required >= ${minPos}), observed=${JSON.stringify(v.observed_subject)}, rationale=${JSON.stringify(v.rationale)}`)
    }
  }
  checkNeg("wrong-subject prompt on shot.1", params.negativePromptVerdict)
  checkNeg("wrong-subject synthetic PNG on target prompt", params.negativeImageVerdict)
  checkPos("shot.1", params.positiveShot)
  checkPos("cut.1", params.positiveCut)
}

function parseScoreBound(envName: string, fallback: number): number {
  const raw = process.env[envName]?.trim()
  if (!raw) return fallback
  const n = Number(raw)
  if (!Number.isFinite(n) || n < 0 || n > 10) throw new Error(`Invalid ${envName}=${JSON.stringify(raw)} (expected 0..10)`)
  return n
}

async function completeViaOpenAiHttp(
  turns: VlmPromptTurn[],
  opts: { baseUrl: string; model: string; apiKey: string | null; seed: number; maxTokens: number; fetchFn: VlmFetchFn },
): Promise<string[]> {
  const clean = opts.baseUrl.replace(/\/+$/, ""), endpoint = clean.endsWith("/chat/completions") ? clean : `${clean}/chat/completions`
  const out: string[] = []
  for (const turn of turns) {
    const content: Array<Record<string, unknown>> = turn.images.map((p) => {
      const ext = path.extname(p).toLowerCase()
      const mime = ext === ".jpg" || ext === ".jpeg" ? "image/jpeg" : ext === ".webp" ? "image/webp" : "image/png"
      return { type: "image_url", image_url: { url: `data:${mime};base64,${fs.readFileSync(p).toString("base64")}` } }
    })
    content.push({ type: "text", text: turn.text })
    const headers: Record<string, string> = { "content-type": "application/json", ...(opts.apiKey ? { authorization: `Bearer ${opts.apiKey}` } : {}) }
    const resp = await opts.fetchFn(endpoint, {
      method: "POST", headers,
      body: JSON.stringify({ model: opts.model, temperature: 0, max_tokens: opts.maxTokens, seed: opts.seed, messages: [{ role: "system", content: VLM_JUDGE_SYSTEM_PROMPT }, { role: "user", content }] }),
    })
    const bodyText = await resp.text()
    if (!resp.ok) throw new Error(`HTTP VLM judge returned ${resp.status} from ${endpoint}: ${bodyText.slice(0, 300)}`)
    const msg = (JSON.parse(bodyText) as { choices?: Array<{ message?: { content?: unknown } }> }).choices?.[0]?.message?.content
    if (typeof msg !== "string" || !msg.trim()) throw new Error(`HTTP VLM judge missing choices[0].message.content: ${bodyText.slice(0, 300)}`)
    out.push(msg)
  }
  return out
}

function assertExistingImages(label: string, paths: string[]): string[] {
  const resolved = paths.map((p) => path.resolve(p))
  if (!resolved.length) throw new Error(`VLM judge requires at least 1 image for ${label}`)
  for (const p of resolved) if (!fs.existsSync(p)) throw new Error(`VLM judge missing image for ${label}: ${p}`)
  return resolved
}

/** Run mandatory positive (`shot.1`, `cut.1`) + negative-control VLM checks and assert verdicts. */
export async function runVlmVisualJudge(params: RunVlmVisualJudgeParams): Promise<VlmVisualContentReceipt> {
  const cfg = params.config ?? {}
  const vlmTool = (cfg.vlmTool ?? process.env.COZY_UI4_VLM_TOOL?.trim() ?? DEFAULT_UI4_VLM_TOOL) || DEFAULT_UI4_VLM_TOOL
  const vlmUrl = cfg.vlmUrl !== undefined ? cfg.vlmUrl : (process.env.COZY_UI4_VLM_URL?.trim() || null)
  const vlmModel = (cfg.vlmModel ?? process.env.COZY_UI4_VLM_MODEL?.trim() ?? vlmTool) || vlmTool
  const vlmApiKey = cfg.vlmApiKey !== undefined ? cfg.vlmApiKey : (process.env.COZY_UI4_VLM_API_KEY?.trim() || null)
  const minPositiveScore = cfg.minPositiveScore ?? parseScoreBound("COZY_UI4_VLM_MIN_SCORE", DEFAULT_UI4_VLM_MIN_SCORE)
  const maxNegativeScore = cfg.maxNegativeScore ?? parseScoreBound("COZY_UI4_VLM_MAX_NEG_SCORE", DEFAULT_UI4_VLM_MAX_NEG_SCORE)
  if (maxNegativeScore >= minPositiveScore) throw new Error(`Invalid VLM thresholds: maxNegativeScore (${maxNegativeScore}) >= minPositiveScore (${minPositiveScore})`)
  const negativePrompt = cfg.negativePrompt?.trim() || DEFAULT_NEGATIVE_CONTROL_PROMPT
  const seed = cfg.seed ?? 0, maxTokens = cfg.maxTokens ?? 384
  const shotImages = assertExistingImages("shot.1", params.shotImagePaths), cutImages = assertExistingImages("cut.1", params.cutImagePaths)
  fs.mkdirSync(params.evidenceDir, { recursive: true })
  const negativeImagePath = path.resolve(path.join(params.evidenceDir, "vlm_negative_control.png"))
  fs.writeFileSync(negativeImagePath, generateNegativeControlPng(256, 256))

  const turns: VlmPromptTurn[] = [
    { text: buildVlmSubjectJudgePrompt(params.targetPrompt, shotImages.length, "shot.1"), images: shotImages },
    { text: buildVlmSubjectJudgePrompt(params.targetPrompt, cutImages.length, "cut.1"), images: cutImages },
    { text: buildVlmSubjectJudgePrompt(negativePrompt, shotImages.length, "shot.1 (negative-prompt control)"), images: shotImages },
    { text: buildVlmSubjectJudgePrompt(params.targetPrompt, 1, "negative-control synthetic pattern"), images: [negativeImagePath] },
  ]
  const backend: "cozy_run" | "openai_http" = vlmUrl ? "openai_http" : "cozy_run"
  const rawTexts = vlmUrl
    ? await completeViaOpenAiHttp(turns, { baseUrl: vlmUrl, model: vlmModel, apiKey: vlmApiKey, seed, maxTokens, fetchFn: params.fetchFn ?? fetch })
    : (() => {
        const reqPath = path.resolve(path.join(params.evidenceDir, "vlm_judge_request.json"))
        fs.writeFileSync(reqPath, JSON.stringify(buildCozyRunVlmAskPayload(turns, { seed, maxTokens, temperature: 0 }), null, 2) + "\n")
        return parseCozyRunAskTexts(params.runCozyCli(buildCozyRunVlmArgs(vlmTool, reqPath, params.machine), params.projectDir), turns.length)
      })()

  const [positiveShot, positiveCut, negativePromptVerdict, negativeImageVerdict] = rawTexts.map(parseVlmJudgeVerdict)
  const toolLabel = backend === "openai_http" ? vlmModel : vlmTool
  const receipt: VlmVisualContentReceipt = {
    backend, vlm_tool: toolLabel, machine: backend === "cozy_run" ? params.machine : null, vlm_url: backend === "openai_http" ? vlmUrl : null,
    min_positive_score: minPositiveScore, max_negative_score: maxNegativeScore, target_prompt: params.targetPrompt,
    positive_shot: { ...positiveShot, vlm_tool: toolLabel, images_sent: shotImages },
    positive_cut: { ...positiveCut, vlm_tool: toolLabel, images_sent: cutImages },
    negative_control: {
      negative_prompt: negativePrompt, negative_image_path: negativeImagePath, negative_prompt_images_sent: shotImages,
      negative_image_verdict: negativeImageVerdict, negative_prompt_verdict: negativePromptVerdict,
      control_rejected: !negativePromptVerdict.matches_subject && negativePromptVerdict.score_0_10 <= maxNegativeScore && !negativeImageVerdict.matches_subject && negativeImageVerdict.score_0_10 <= maxNegativeScore,
    },
  }
  fs.writeFileSync(path.join(params.evidenceDir, "vlm-judge-verdict.json"), JSON.stringify(receipt, null, 2) + "\n")
  assertVlmVisualContent({ positiveShot, positiveCut, negativePromptVerdict, negativeImageVerdict, minPositiveScore, maxNegativeScore })
  return receipt
}

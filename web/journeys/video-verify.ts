import type { Page } from "@playwright/test"
import fs from "node:fs"
import path from "node:path"

export interface TakeClipRecord { clip?: string; in?: number; out?: number; sha256?: string }
export interface TakeRecord {
  number?: number; state?: string; id?: string; origin?: string; run?: number | null; run_id?: string | null
  tool?: string | null; seed?: number | null; availability?: string; file?: string; sha256?: string; media?: string
  width?: number; height?: number; frames?: number; fps?: number; duration_ms?: number
  warnings?: string[]; error?: { code?: string; message?: string } | null
  fields?: Record<string, unknown> | null; outputs?: Record<string, string>; execution_ms?: number; clips?: TakeClipRecord[]
}
export interface NodesGetResponse {
  nodes: Record<string, { kind?: string; takes?: TakeRecord[]; [key: string]: unknown }>
  warnings?: string[]; rev?: string
}
export interface RunRecord {
  id: string; number: number; target: string; machine?: string | null; status: string
  created_at_ms?: number; execution_ms?: number | null
  memo?: { computation?: string; memoized?: boolean; basis?: string } | null
  reason?: { code?: string; message?: string } | null
  warnings?: Array<{ code?: string; message?: string } | string>
  adjustments?: Array<Record<string, unknown>>
  request?: { target?: string; input?: Record<string, unknown>; seed?: number | null } | null
}
export interface InspectReport {
  take: string; take_id: string; sha256: string; rev: string; duration_s?: number | null; frames?: number | null
  samples: Array<{ requested_s?: number; frame: number; time_s: number; cell: number }>
  sheet?: string | null; columns?: number | null
  motion?: { mean_change: number; peak_frame: number; peak_time_s: number; peak_change: number; possible_cuts_s?: number[] } | null
  audio?: { present: boolean; sample_rate?: number | null; channels?: number | null; peak_dbfs?: number | null; integrated_lufs?: number | null; silence_s?: number | null; waveform?: string | null } | null
}
export interface FrameStats {
  width: number; height: number; sampleWidth: number; sampleHeight: number
  lumaMean: number; lumaStddev: number; minChannel: number; maxChannel: number
  meanR: number; meanG: number; meanB: number; saturationMean: number
  topHalfLumaMean: number; bottomHalfLumaMean: number; clippedBlackFraction: number; clippedWhiteFraction: number
}
export interface FrameDelta { fromLabel: string; toLabel: string; mae_0_255: number; changedPixelFraction: number }
export interface CapturedKeyframe { label: string; timeS: number; pngPath: string; stats: FrameStats }
export interface VideoPlaybackSample {
  src: string; readyState: number; videoWidth: number; videoHeight: number
  duration: number; startTime: number; endTime: number; advancedS: number; errorCode: number | null
}
export interface VideoShotPlan { yaml: string; expectedDurationS: number; expectAudio: boolean; normalizedTool: string }
export interface PromptMatchResult {
  persistedPrompt: string; submittedPrompt: string; matchedAnchorGroups: string[]
  tokenCount: number; avgTokenLength: number; singleCharTokenRatio: number
}
export interface TakeAndRunVerification {
  takeId: string; sha256: string; runId: string; runNumber: number; promptMatch: PromptMatchResult
}
interface RawBrowserFrame {
  label: string; timeS: number; width: number; height: number; sampleWidth: number; sampleHeight: number
  rgba: number[]; pngDataUrl: string
}

const FORBIDDEN_SIGNALS: Array<[string, RegExp]> = [
  ["option_retired", /\boption_retired\b/i],
  ["retired_field", /\bretired\s+(?:field|option|key)\b/i],
  ["empty_prompt_fallback", /\b(?:empty\s+prompt|prompt\s+is\s+empty|missing\s+prompt|fallback\s+prompt)\b/i],
  ["encode_only_checkpoint", /\bencode_only_checkpoint\b/i],
]

export function normalizeToolId(id: string): string {
  const s = id.trim().toLowerCase()
  const at = s.indexOf("@")
  return at >= 0 ? s.slice(0, at) : s
}

export function toolMatches(actual: string | null | undefined, expected: string): boolean {
  if (!actual) return false
  const a = normalizeToolId(actual), e = normalizeToolId(expected)
  return Boolean(a && e) && (a === e || a.endsWith(`/${e}`))
}

/** Build tool-appropriate video YAML using single-field `prompt` + `duration_s` (never retired keys). */
export function buildVideoShotYaml(nodeName: string, videoTool: string, prompt: string, seed: number): VideoShotPlan {
  const normalizedTool = normalizeToolId(videoTool), q = JSON.stringify(prompt)
  if (normalizedTool.startsWith("minimax-h3/") || normalizedTool.endsWith("/minimax-h3/generate")) {
    return {
      yaml: `${nodeName}:\n  kind: video\n  ${videoTool}:\n    prompt: ${q}\n    duration_s: 5\n    aspect_ratio: "16:9"\n    turbo: true\n    seed: ${seed}\n`,
      expectedDurationS: 5, expectAudio: true, normalizedTool,
    }
  }
  const isLtx = normalizedTool.startsWith("ltx-2.5/") || normalizedTool.endsWith("/ltx-2.5/generate")
  return {
    yaml: `${nodeName}:\n  kind: video\n  ${videoTool}:\n    prompt: ${q}\n    duration_s: 3\n    resolution: 720p\n    aspect_ratio: "16:9"${isLtx ? "\n    audio: true" : ""}\n    seed: ${seed}\n`,
    expectedDurationS: 3, expectAudio: isLtx, normalizedTool,
  }
}

export function extractBoundPromptText(input: Record<string, unknown> | null | undefined): string | null {
  if (!input || typeof input !== "object") return null
  const raw = input.prompt
  if (typeof raw === "string") return raw
  return raw && typeof raw === "object" && typeof (raw as { text?: unknown }).text === "string"
    ? (raw as { text: string }).text
    : null
}

export function findForbiddenFallbackSignals(value: unknown, pathLabel = "root"): string[] {
  const hits: string[] = []
  const visit = (node: unknown, loc: string) => {
    if (typeof node === "string") {
      for (const [label, rx] of FORBIDDEN_SIGNALS) if (rx.test(node)) hits.push(`${loc} matched ${label}: ${node.slice(0, 200)}`)
    } else if (Array.isArray(node)) {
      node.forEach((item, idx) => visit(item, `${loc}[${idx}]`))
    } else if (node && typeof node === "object") {
      for (const [k, v] of Object.entries(node as Record<string, unknown>)) visit(v, `${loc}.${k}`)
    }
  }
  visit(value, pathLabel)
  return hits
}

export function assertRenderNdjsonClean(rawNdjson: string, nodeName: string): { takeEvent: Record<string, unknown>; events: Array<Record<string, unknown>> } {
  const events = rawNdjson.split(/\r?\n/).map((l) => l.trim()).filter(Boolean).map((l) => JSON.parse(l) as Record<string, unknown>)
  if (!events.length) throw new Error(`cozy render ${nodeName} produced no NDJSON events`)
  const failed = events.find((e) => e.type === "render_failed" || e.error != null)
  if (failed) throw new Error(`cozy render ${nodeName} failed: ${JSON.stringify(failed)}`)
  const forbidden = findForbiddenFallbackSignals(events, `render(${nodeName})`)
  if (forbidden.length) throw new Error(`cozy render ${nodeName} emitted forbidden signal:\n  ${forbidden.join("\n  ")}`)
  const takeEv = events.find((e) => e.type === "take" && (e.take as { name?: unknown } | undefined)?.name === nodeName)
  const takeObj = takeEv?.take as Record<string, unknown> | undefined
  if (!takeObj || takeObj.state !== "done") throw new Error(`cozy render ${nodeName} did not land a completed take: ${JSON.stringify(takeEv)}`)
  return { takeEvent: takeObj, events }
}

/**
 * Verify that the prompt round-tripped cleanly from Calcifer's take metadata into the submitted run
 * request without being dropped, swapped, or corrupted into single-letter token garbage (#5054).
 * Note: semantic alignment of the actual rendered video pixels is enforced by `vlm-judge.ts` + its
 * mandatory negative controls, not by this string round-trip check alone.
 */
export function assertPromptAlignment(params: {
  expectedPrompt: string; persistedPrompt: unknown; submittedPrompt: string | null; requiredAnchorGroups: string[][]
}): PromptMatchResult {
  const expected = params.expectedPrompt.trim()
  if (!expected) throw new Error("expectedPrompt must be non-empty")
  if (typeof params.persistedPrompt !== "string" || !params.persistedPrompt.trim()) {
    throw new Error(`Take persisted prompt is missing or empty (got ${JSON.stringify(params.persistedPrompt)})`)
  }
  if (params.persistedPrompt.trim() !== expected) {
    throw new Error(`Take persisted prompt mismatch:\n  expected: ${JSON.stringify(expected)}\n  actual:   ${JSON.stringify(params.persistedPrompt.trim())}`)
  }
  const submitted = params.submittedPrompt?.trim() ?? ""
  if (submitted.length < 20) throw new Error(`Submitted run prompt is empty or truncated (${submitted.length} chars): ${JSON.stringify(submitted)}`)
  // Rejects encode-only rewriter garbage (e.g. #5054 emitting 256 random single-letter tokens).
  const alphaTokens = submitted.split(/\s+/).map((t) => t.replace(/^[^A-Za-z0-9]+|[^A-Za-z0-9]+$/g, "")).filter(Boolean)
  if (alphaTokens.length < 4) throw new Error(`Submitted run prompt has too few words (${alphaTokens.length})`)
  const singleCharTokenRatio = alphaTokens.filter((t) => t.length === 1).length / alphaTokens.length
  const avgTokenLength = alphaTokens.reduce((s, t) => s + t.length, 0) / alphaTokens.length
  if (singleCharTokenRatio >= 0.35 || avgTokenLength < 3.0) {
    throw new Error(`Submitted run prompt appears corrupted/garbage (singleCharRatio=${singleCharTokenRatio.toFixed(2)}, avgTokenLen=${avgTokenLength.toFixed(2)}): ${JSON.stringify(submitted.slice(0, 200))}`)
  }
  const lower = submitted.toLowerCase()
  const matchedAnchorGroups = params.requiredAnchorGroups.map((group) => {
    const hit = group.find((alias) => new RegExp(`\\b${alias.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`, "i").test(lower))
    if (!hit) throw new Error(`Submitted run prompt failed semantic keyword match: expected one of [${group.join(", ")}] in ${JSON.stringify(submitted.slice(0, 260))}`)
    return hit
  })
  return { persistedPrompt: params.persistedPrompt.trim(), submittedPrompt: submitted, matchedAnchorGroups, tokenCount: alphaTokens.length, avgTokenLength, singleCharTokenRatio }
}

export function assertGeneratedTakeAndRunMatch(params: {
  take: TakeRecord | undefined; run: RunRecord | undefined; expectedTool: string; expectedMachine: string
  expectedPrompt: string; requiredAnchorGroups: string[][]; expectedSeed?: number
  testStartedAtMs: number; allowMemoized?: boolean; nodeWarnings?: string[]
}): TakeAndRunVerification {
  const { take, run } = params
  if (!take || take.number !== 1 || take.state !== "done" || take.origin !== "generated") {
    throw new Error(`Invalid generated take provenance: ${JSON.stringify(take)}`)
  }
  if (!take.id?.trim() || !take.sha256?.startsWith("sha256:")) throw new Error(`Take missing id/sha256: ${JSON.stringify(take)}`)
  if (take.availability && take.availability !== "local") throw new Error(`Take availability is ${take.availability}, expected local`)
  if (take.error) throw new Error(`Take recorded error: ${JSON.stringify(take.error)}`)
  if (!toolMatches(take.tool, params.expectedTool)) throw new Error(`Take tool ${JSON.stringify(take.tool)} != ${params.expectedTool}`)
  if (!run || run.status !== "completed" || run.reason) throw new Error(`Run not cleanly completed: status=${run?.status} reason=${JSON.stringify(run?.reason)}`)
  if (take.run_id && run.id !== take.run_id) throw new Error(`Take run_id (${take.run_id}) != run.id (${run.id})`)
  if (take.run != null && run.number !== take.run) throw new Error(`Take run (${take.run}) != run.number (${run.number})`)
  if (!toolMatches(run.target, params.expectedTool) || !toolMatches(run.request?.target, params.expectedTool)) {
    throw new Error(`Run target (${run.target} / ${run.request?.target}) != ${params.expectedTool}`)
  }
  if (params.expectedMachine && run.machine && run.machine !== params.expectedMachine) throw new Error(`Run executed on ${run.machine}, expected ${params.expectedMachine}`)
  if (!params.allowMemoized && run.memo?.memoized === true) throw new Error(`Run ${run.id} returned memoized/cached media`)
  if (typeof run.execution_ms !== "number" || run.execution_ms <= 0) throw new Error(`Run ${run.id} execution_ms=${String(run.execution_ms)}`)
  if (typeof run.created_at_ms === "number" && run.created_at_ms < params.testStartedAtMs - 10_000) {
    throw new Error(`Run ${run.id} appears stale (created_at_ms=${run.created_at_ms} < ${params.testStartedAtMs})`)
  }
  if (params.expectedSeed != null && run.request?.seed != null && run.request.seed !== params.expectedSeed) {
    throw new Error(`Run seed ${run.request.seed} != expected ${params.expectedSeed}`)
  }
  const forbidden = [
    ...findForbiddenFallbackSignals(take.warnings ?? [], "take.warnings"),
    ...findForbiddenFallbackSignals(run.warnings ?? [], "run.warnings"),
    ...findForbiddenFallbackSignals(run.adjustments ?? [], "run.adjustments"),
    ...findForbiddenFallbackSignals(params.nodeWarnings ?? [], "node.warnings"),
  ]
  if (forbidden.length) throw new Error(`Forbidden fallback/retired signal:\n  ${forbidden.join("\n  ")}`)
  const promptMatch = assertPromptAlignment({
    expectedPrompt: params.expectedPrompt,
    persistedPrompt: take.fields?.prompt,
    submittedPrompt: extractBoundPromptText(run.request?.input),
    requiredAnchorGroups: params.requiredAnchorGroups,
  })
  return { takeId: take.id, sha256: take.sha256, runId: run.id, runNumber: run.number, promptMatch }
}

export function assertComposedCutTake(params: {
  cutTake: TakeRecord | undefined; shotTakeId: string; shotSha256: string; expectedOutFrames: number
}): { takeId: string; sha256: string } {
  const { cutTake, shotTakeId, shotSha256, expectedOutFrames } = params
  if (!cutTake || cutTake.number !== 1 || cutTake.state !== "done" || cutTake.origin !== "composed") {
    throw new Error(`Invalid composed cut take: ${JSON.stringify(cutTake)}`)
  }
  if (!cutTake.id || cutTake.id === shotTakeId) throw new Error(`Cut take id must differ from shot (${cutTake.id})`)
  if (!cutTake.sha256?.startsWith("sha256:") || cutTake.sha256 === shotSha256) {
    throw new Error(`Cut take sha256 must be a distinct composed video (${cutTake.sha256})`)
  }
  const matched = (cutTake.clips ?? []).find((c) => c.clip === "<shot.1>" && c.sha256 === shotSha256 && (c.out == null || c.out === expectedOutFrames))
  if (!matched) throw new Error(`Cut clips missing <shot.1> with exact sha256 ${shotSha256}: ${JSON.stringify(cutTake.clips)}`)
  return { takeId: cutTake.id, sha256: cutTake.sha256 }
}

export function assertMediaInspection(
  report: InspectReport,
  opts: {
    label: string; expectedTakeId: string; expectedSha256: string; minFrames: number
    expectedFrames?: { target: number; tolerance: number }; minDurationS: number; maxDurationS: number; requireAudio: boolean
  },
): void {
  if (report.take_id !== opts.expectedTakeId || report.sha256 !== opts.expectedSha256) {
    throw new Error(`${opts.label}: inspect identity mismatch (${report.take_id}/${report.sha256})`)
  }
  const frames = report.frames ?? 0
  if (frames < opts.minFrames) throw new Error(`${opts.label}: frame count ${frames} < ${opts.minFrames}`)
  if (opts.expectedFrames && Math.abs(frames - opts.expectedFrames.target) > opts.expectedFrames.tolerance) {
    throw new Error(`${opts.label}: frame count ${frames} outside ${opts.expectedFrames.target} ± ${opts.expectedFrames.tolerance}`)
  }
  const dur = report.duration_s
  if (typeof dur !== "number" || !Number.isFinite(dur) || dur < opts.minDurationS || dur > opts.maxDurationS) {
    throw new Error(`${opts.label}: duration ${String(dur)}s outside [${opts.minDurationS}, ${opts.maxDurationS}]`)
  }
  if (!report.motion || !(report.motion.mean_change > 0.001) || !(report.motion.peak_change > 0.002)) {
    throw new Error(`${opts.label}: frozen/static video (motion=${JSON.stringify(report.motion)})`)
  }
  if (opts.requireAudio) {
    const a = report.audio
    if (!a?.present) throw new Error(`${opts.label}: missing required audio track`)
    if (!a.sample_rate || a.sample_rate < 8_000 || !a.channels || a.channels < 1) throw new Error(`${opts.label}: invalid audio stream metadata`)
    if (typeof a.peak_dbfs !== "number" || !Number.isFinite(a.peak_dbfs) || a.peak_dbfs <= -45) throw new Error(`${opts.label}: audio track silent (peak_dbfs=${String(a.peak_dbfs)})`)
    if (typeof a.integrated_lufs !== "number" || !Number.isFinite(a.integrated_lufs) || a.integrated_lufs <= -60) throw new Error(`${opts.label}: audio track silent (integrated_lufs=${String(a.integrated_lufs)})`)
    if (typeof a.silence_s === "number" && Number.isFinite(a.silence_s) && a.silence_s >= dur * 0.9) throw new Error(`${opts.label}: audio track mostly silent (${a.silence_s.toFixed(2)}s / ${dur.toFixed(2)}s)`)
  }
}

export function computeRgbaFrameStats(
  rgba: Uint8Array | Uint8ClampedArray | number[], width: number, height: number, sampleWidth = width, sampleHeight = height,
): FrameStats {
  const count = sampleWidth * sampleHeight
  if (count <= 0 || rgba.length < count * 4) throw new Error(`Invalid RGBA buffer for ${sampleWidth}x${sampleHeight}`)
  let sumY = 0, sumYSq = 0, sumR = 0, sumG = 0, sumB = 0, sumSat = 0
  let minC = 255, maxC = 0, black = 0, white = 0, topY = 0, topN = 0, botY = 0, botN = 0
  const halfH = Math.max(1, Math.floor(sampleHeight / 2))
  for (let p = 0; p < count; p += 1) {
    const i = p * 4, r = rgba[i], g = rgba[i + 1], b = rgba[i + 2]
    const cMin = Math.min(r, g, b), cMax = Math.max(r, g, b)
    if (cMin < minC) minC = cMin
    if (cMax > maxC) maxC = cMax
    const y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    sumY += y; sumYSq += y * y; sumR += r; sumG += g; sumB += b
    sumSat += cMax > 0 ? (cMax - cMin) / cMax : 0
    if (y <= 8) black += 1
    if (y >= 247) white += 1
    if (Math.floor(p / sampleWidth) < halfH) { topY += y; topN += 1 } else { botY += y; botN += 1 }
  }
  const lumaMean = sumY / count
  return {
    width, height, sampleWidth, sampleHeight, lumaMean,
    lumaStddev: Math.sqrt(Math.max(0, sumYSq / count - lumaMean * lumaMean)),
    minChannel: minC, maxChannel: maxC, meanR: sumR / count, meanG: sumG / count, meanB: sumB / count,
    saturationMean: sumSat / count, topHalfLumaMean: topN ? topY / topN : lumaMean, bottomHalfLumaMean: botN ? botY / botN : lumaMean,
    clippedBlackFraction: black / count, clippedWhiteFraction: white / count,
  }
}

export function computeRgbaFrameDelta(
  fromLabel: string, a: Uint8Array | Uint8ClampedArray | number[], toLabel: string, b: Uint8Array | Uint8ClampedArray | number[],
): FrameDelta {
  const pixels = Math.min(Math.floor(a.length / 4), Math.floor(b.length / 4))
  if (pixels <= 0) throw new Error(`Empty frame comparison (${fromLabel} vs ${toLabel})`)
  let absSum = 0, changed = 0
  for (let p = 0; p < pixels; p += 1) {
    const i = p * 4, dr = Math.abs(a[i] - b[i]), dg = Math.abs(a[i + 1] - b[i + 1]), db = Math.abs(a[i + 2] - b[i + 2])
    absSum += dr + dg + db
    if (Math.max(dr, dg, db) >= 8) changed += 1
  }
  return { fromLabel, toLabel, mae_0_255: absSum / (pixels * 3), changedPixelFraction: changed / pixels }
}

export function assertBrowserKeyframesValid(
  keyframes: CapturedKeyframe[], deltas: FrameDelta[],
  opts: { label: string; minFrames: number; minWidth?: number; minHeight?: number; minStddev?: number; requireDaylightColorSanity?: boolean },
): void {
  const minW = opts.minWidth ?? 256, minH = opts.minHeight ?? 144, minStd = opts.minStddev ?? 8
  if (keyframes.length < opts.minFrames) throw new Error(`${opts.label}: expected >= ${opts.minFrames} keyframes, got ${keyframes.length}`)
  const lumas: number[] = []
  let maxSat = 0, maxSpread = 0
  for (const kf of keyframes) {
    const s = kf.stats
    if (s.width < minW || s.height < minH) throw new Error(`${opts.label} [${kf.label}]: ${s.width}x${s.height} < ${minW}x${minH}`)
    if (s.lumaStddev < minStd) throw new Error(`${opts.label} [${kf.label}]: blank/flat frame (stddev=${s.lumaStddev.toFixed(2)} < ${minStd})`)
    if (s.maxChannel - s.minChannel < 30) throw new Error(`${opts.label} [${kf.label}]: low dynamic range (${s.maxChannel - s.minChannel})`)
    if (s.lumaMean < 12 || s.lumaMean > 245 || s.clippedBlackFraction >= 0.9 || s.clippedWhiteFraction >= 0.9) {
      throw new Error(`${opts.label} [${kf.label}]: clipped/blank lumaMean=${s.lumaMean.toFixed(1)}`)
    }
    lumas.push(s.lumaMean)
    maxSat = Math.max(maxSat, s.saturationMean)
    maxSpread = Math.max(maxSpread, Math.max(s.meanR, s.meanG, s.meanB) - Math.min(s.meanR, s.meanG, s.meanB))
  }
  if (!deltas.length) throw new Error(`${opts.label}: missing inter-frame motion deltas`)
  const maxMae = Math.max(...deltas.map((d) => d.mae_0_255)), meanMae = deltas.reduce((s, d) => s + d.mae_0_255, 0) / deltas.length
  const maxChanged = Math.max(...deltas.map((d) => d.changedPixelFraction))
  if (maxMae < 1.5 || meanMae < 0.8 || maxChanged < 0.01) {
    throw new Error(`${opts.label}: frozen/static video (maxMae=${maxMae.toFixed(3)}, meanMae=${meanMae.toFixed(3)}, maxChanged=${maxChanged.toFixed(4)})`)
  }
  if (opts.requireDaylightColorSanity) {
    lumas.sort((a, b) => a - b)
    if (lumas[Math.floor(lumas.length / 2)] < 25) throw new Error(`${opts.label}: sunlit scene unexpectedly dark`)
    if (maxSat < 0.04 && maxSpread < 6) throw new Error(`${opts.label}: sunlit scene unexpectedly monochrome`)
  }
}

function persistKeyframes(rawFrames: RawBrowserFrame[], outputDir: string, filePrefix: string): { keyframes: CapturedKeyframe[]; deltas: FrameDelta[] } {
  fs.mkdirSync(outputDir, { recursive: true })
  const keyframes = rawFrames.map((f) => {
    const pngPath = path.join(outputDir, `${filePrefix}_${f.label}.png`)
    fs.writeFileSync(pngPath, Buffer.from(f.pngDataUrl.replace(/^data:image\/png;base64,/, ""), "base64"))
    return { label: f.label, timeS: f.timeS, pngPath, stats: computeRgbaFrameStats(f.rgba, f.width, f.height, f.sampleWidth, f.sampleHeight) }
  })
  const deltas: FrameDelta[] = []
  for (let i = 0; i < rawFrames.length; i += 1) {
    for (let j = i + 1; j < rawFrames.length; j += 1) deltas.push(computeRgbaFrameDelta(rawFrames[i].label, rawFrames[i].rgba, rawFrames[j].label, rawFrames[j].rgba))
  }
  return { keyframes, deltas }
}

export async function verifyVideoPlaysForward(
  page: Page, videoSelector: string,
  opts: { playButtonSelector?: string; expectedSrcSubstring?: string; minDurationS?: number; maxDurationS?: number; minAdvanceS?: number; timeoutMs?: number },
): Promise<VideoPlaybackSample> {
  const timeout = opts.timeoutMs ?? 15_000, minAdvanceS = opts.minAdvanceS ?? 0.15
  if (opts.playButtonSelector) {
    const btn = page.locator(opts.playButtonSelector).first()
    if (await btn.isVisible().catch(() => false)) await btn.click()
  }
  const read = () => page.evaluate((sel) => {
    const v = document.querySelector(sel) as HTMLVideoElement | null
    return v ? { src: v.currentSrc || v.src || "", readyState: v.readyState, videoWidth: v.videoWidth, videoHeight: v.videoHeight, duration: v.duration, currentTime: v.currentTime, errorCode: v.error ? v.error.code : null } : null
  }, videoSelector)
  await page.waitForFunction((sel) => { const v = document.querySelector(sel) as HTMLVideoElement | null; return Boolean(v && v.readyState >= 2 && v.videoWidth > 0 && v.videoHeight > 0) }, videoSelector, { timeout })
  const start = await read()
  if (!start || start.errorCode !== null) throw new Error(`Video failed to open (error=${start?.errorCode})`)
  if (opts.expectedSrcSubstring && !start.src.includes(opts.expectedSrcSubstring)) throw new Error(`Video src ${start.src} missing expected digest ${opts.expectedSrcSubstring}`)
  await page.waitForFunction(({ sel, target }) => { const v = document.querySelector(sel) as HTMLVideoElement | null; return Boolean(v && v.readyState >= 2 && v.currentTime >= target) }, { sel: videoSelector, target: start.currentTime + minAdvanceS }, { timeout })
  const end = await read()
  if (!end || end.errorCode !== null) throw new Error(`Video playback error (${end?.errorCode})`)
  if (end.videoWidth < 256 || end.videoHeight < 144) throw new Error(`Video too small: ${end.videoWidth}x${end.videoHeight}`)
  if (!Number.isFinite(end.duration) || end.duration <= 0) throw new Error(`Invalid video duration: ${end.duration}`)
  if (opts.minDurationS != null && end.duration < opts.minDurationS) throw new Error(`Video duration ${end.duration}s < ${opts.minDurationS}s`)
  if (opts.maxDurationS != null && end.duration > opts.maxDurationS) throw new Error(`Video duration ${end.duration}s > ${opts.maxDurationS}s`)
  return { src: start.src, readyState: end.readyState, videoWidth: end.videoWidth, videoHeight: end.videoHeight, duration: end.duration, startTime: start.currentTime, endTime: end.currentTime, advancedS: end.currentTime - start.currentTime, errorCode: end.errorCode }
}

async function snapshotCurrentVideoFrame(page: Page, videoSelector: string, label: string): Promise<RawBrowserFrame> {
  return page.evaluate(({ sel, lbl }): RawBrowserFrame => {
    const v = document.querySelector(sel) as HTMLVideoElement | null
    if (!v || v.readyState < 2 || !v.videoWidth || !v.videoHeight || v.error) throw new Error(`Video unavailable for ${lbl}`)
    const sw = Math.min(v.videoWidth, 160), sh = Math.max(1, Math.round((sw * v.videoHeight) / v.videoWidth))
    const sc = Object.assign(document.createElement("canvas"), { width: sw, height: sh })
    const pc = Object.assign(document.createElement("canvas"), { width: v.videoWidth, height: v.videoHeight })
    const sctx = sc.getContext("2d", { willReadFrequently: true }), pctx = pc.getContext("2d")
    if (!sctx || !pctx) throw new Error("2d context unavailable")
    sctx.drawImage(v, 0, 0, sw, sh); pctx.drawImage(v, 0, 0, v.videoWidth, v.videoHeight)
    return { label: lbl, timeS: v.currentTime, width: v.videoWidth, height: v.videoHeight, sampleWidth: sw, sampleHeight: sh, rgba: Array.from(sctx.getImageData(0, 0, sw, sh).data), pngDataUrl: pc.toDataURL("image/png") }
  }, { sel: videoSelector, lbl: label })
}

export async function extractSeekedVideoKeyframes(
  page: Page, videoSelector: string, outputDir: string, filePrefix: string,
): Promise<{ keyframes: CapturedKeyframe[]; deltas: FrameDelta[] }> {
  const duration = await page.evaluate((sel) => {
    const v = document.querySelector(sel) as HTMLVideoElement | null
    if (!v || !Number.isFinite(v.duration) || v.duration <= 0) throw new Error(`Video metadata unavailable: ${sel}`)
    v.pause()
    return v.duration
  }, videoSelector)
  const rawFrames: RawBrowserFrame[] = []
  for (const [label, t] of [["start", Math.min(0.15, duration * 0.08)], ["mid", duration * 0.5], ["end", Math.max(duration - 0.2, duration * 0.88)]] as const) {
    const clamped = Math.max(0, Math.min(Math.max(0, duration - 0.04), t))
    await page.evaluate(async ({ sel, target }) => {
      const v = document.querySelector(sel) as HTMLVideoElement | null
      if (!v) throw new Error(`Video gone: ${sel}`)
      if (Math.abs(v.currentTime - target) >= 0.005 || v.readyState < 2) {
        await new Promise<void>((resolve, reject) => {
          const timer = window.setTimeout(() => reject(new Error(`Seek timeout at ${target.toFixed(2)}s`)), 12_000)
          const done = () => { window.clearTimeout(timer); resolve() }
          v.addEventListener("seeked", done, { once: true })
          v.addEventListener("error", () => { window.clearTimeout(timer); reject(new Error(`Video seek error at ${target.toFixed(2)}s`)) }, { once: true })
          v.currentTime = target
        })
      }
      await new Promise<void>((r) => requestAnimationFrame(() => requestAnimationFrame(() => r())))
    }, { sel: videoSelector, target: clamped })
    rawFrames.push(await snapshotCurrentVideoFrame(page, videoSelector, label))
  }
  return persistKeyframes(rawFrames, outputDir, filePrefix)
}

export async function captureLivePlaybackKeyframes(
  page: Page, videoSelector: string, outputDir: string, filePrefix: string, minDeltaS = 0.2,
): Promise<{ keyframes: CapturedKeyframe[]; deltas: FrameDelta[] }> {
  const early = await snapshotCurrentVideoFrame(page, videoSelector, "early")
  await page.waitForFunction(({ sel, target }) => { const v = document.querySelector(sel) as HTMLVideoElement | null; return Boolean(v && v.readyState >= 2 && v.currentTime >= target) }, { sel: videoSelector, target: early.timeS + minDeltaS }, { timeout: 10_000 })
  const late = await snapshotCurrentVideoFrame(page, videoSelector, "late")
  return persistKeyframes([early, late], outputDir, filePrefix)
}

export function copyArtifactIfPresent(sourcePath: string | null | undefined, destPath: string): string | null {
  if (!sourcePath || !fs.existsSync(sourcePath)) return null
  fs.mkdirSync(path.dirname(destPath), { recursive: true })
  fs.copyFileSync(sourcePath, destPath)
  return destPath
}

import type { Client } from "../../api/client"
import { moveBytes } from "../../api/upload"
import type { CanvasStore } from "../CanvasStore"
import type { RawPin } from "./model"
import { hexOf } from "../shown"
import { landedOf } from "../state"
import { versionIn } from "../versions"

/** Resolve a fixed source against the originally chosen take and bytes. The
 * placement callback can arrive just before the server publishes its take ID. */
export function rawPin(store: CanvasStore, name: string, raw: string, expected?: RawPin | null): RawPin | undefined {
  const ref = store.mentionOf(raw.slice(1, -1), name)
  if (!ref?.number) return
  const node = store.get(ref.name)
  const version = versionIn(node?.asset, ref.number)
  const media = version?.main ?? (ref.number === 1 && !version ? landedOf(node) : undefined)
  if (!media || version?.failure || version?.main?.absent) return
  const sha256 = "sha256:" + hexOf(media.sha256)
  if (expected && (sha256 !== expected.sha256 || (expected.takeId && expected.takeId !== version?.id))) return
  return version?.id ? { sha256, takeId: version.id } : { sha256 }
}

type Ask = (images: string[], prompt: string, task: string) => Promise<string>
type View = { digest: string; source: string; time?: number; load: () => Promise<ImageBitmap> }

class UnreadableFrame extends Error {}

// Sample the interior of a clip. Read the exact selected frame again at source
// resolution after the visual model has ranked the candidates.
async function withClip<T>(
  client: Client, path: string, signal: AbortSignal, read: (duration: number, frame: (seconds: number) => Promise<ImageBitmap>) => Promise<T>,
): Promise<T> {
  signal.throwIfAborted()
  const held = await client.transport.media(path)
  const video = document.createElement("video")
  video.muted = true
  const wait = (type: "loadedmetadata" | "seeked", start: () => void) => new Promise<void>((resolve, reject) => {
    signal.throwIfAborted()
    if (video.error) throw new UnreadableFrame()
    const clean = () => {
      video.removeEventListener(type, done)
      video.removeEventListener("error", fail)
      signal.removeEventListener("abort", fail)
    }
    const done = () => { clean(); resolve() }
    const fail = () => { clean(); reject(signal.reason ?? new UnreadableFrame()) }
    video.addEventListener(type, done)
    video.addEventListener("error", fail)
    signal.addEventListener("abort", fail)
    try { start() } catch (e) { clean(); reject(e) }
  })
  try {
    await wait("loadedmetadata", () => held.show(video))
    if (!Number.isFinite(video.duration) || video.duration <= 0) throw new UnreadableFrame()
    return await read(video.duration, async seconds => {
      await wait("seeked", () => { video.currentTime = seconds })
      return createImageBitmap(video).catch(() => { throw new UnreadableFrame() })
    })
  } finally {
    held.release()
  }
}

function pixels(frame: ImageBitmap, box: number[], max = Infinity) {
  const [x, y, w, h] = box
  const scale = Math.min(1, max / Math.max(w, h))
  const out = document.createElement("canvas")
  out.width = Math.max(1, Math.round(w * scale))
  out.height = Math.max(1, Math.round(h * scale))
  const ctx = out.getContext("2d")
  if (!ctx) throw new Error("Cannot read source pixels.")
  ctx.drawImage(frame, x, y, w, h, 0, 0, out.width, out.height)
  return new Promise<File>((resolve, reject) => out.toBlob((blob) => {
    if (blob) resolve(new File([blob], "view.png", { type: "image/png" }))
    else reject(new Error("Could not encode the source view."))
  }, "image/png"))
}

function headBox(bounds: unknown, w: number, h: number) {
  if (Array.isArray(bounds) && bounds.length === 1) bounds = bounds[0]
  if (!Array.isArray(bounds) || bounds.length !== 4 ||
      bounds.some((v) => !Number.isFinite(v) || v < 0 || v > 1000)) return undefined
  const [l, t, r, b] = bounds.map((v, i) => v / 1000 * (i % 2 ? h : w))
  const pad = Math.round(Math.max(r - l, b - t) * 0.12)
  const x = Math.max(0, Math.floor(l) - pad), y = Math.max(0, Math.floor(t) - pad)
  if (r - l < 48 || b - t < 48) return undefined
  return [x, y, Math.min(w, Math.ceil(r) + pad) - x, Math.min(h, Math.ceil(b) + pad) - y]
}

export type ViewEvidence = { source: string; time?: number; box?: number[]; digest: string; role: string }
type Selection = { face: View; body: View; neutral?: View; smile?: View }

// Qwen sometimes encloses a single answer in a Markdown fence or a one-element array.
// Do not silently choose between conflicting answers.
function parseReply(text: string): Record<string, unknown> | undefined {
  const json = text.trim().replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "")
  try {
    let answer: unknown = JSON.parse(json)
    if (Array.isArray(answer) && answer.length === 1) answer = answer[0]
    if (answer && typeof answer === "object" && !Array.isArray(answer)) return answer as Record<string, unknown>
  } catch { /* No usable answer. */ }
}

const rank = 'Views numbered from 1. Choose the sharpest single-person head, the widest view of that same person showing clothing, and the best clear example of each observed expression: relaxed neutral and a genuine smile. Never invent missing expressions. Use 0 for an unavailable view. If identity is ambiguous set ambiguous true. Return only JSON {"face":1,"body":2,"neutral":1,"smile":0,"ambiguous":false}.'
const locate = 'Locate the only prominent person. Give the tight box around the whole head including hair and chin but not shoulders. Coordinates are normalized from 0 to 1000 relative to image width and height. Count all prominent people. Classify the visible expression as neutral, smile or other. If none set head to null. Output only JSON {"people":1,"head":[x_min,y_min,x_max,y_max],"expression":"neutral"}.'

async function selectViews(views: View[], ask: Ask): Promise<Selection> {
  const choose = async (batch: View[]): Promise<Selection | undefined> => {
    if (batch.length === 1) return { face: batch[0], body: batch[0] }
    const answer = parseReply(await ask(batch.map(v => v.digest), rank, "Selecting clear references"))
    if (!answer || answer.ambiguous === true) throw new Error("Choose clear sources of one character.")
    const at = (n: unknown) => typeof n === "number" && Number.isInteger(n) ? batch[n - 1] : undefined
    if (answer.face === 0 && answer.ambiguous === false) return undefined
    const face = at(answer.face)
    if (!face) throw new Error("Choose clear sources of one character.")
    return { face, body: at(answer.body) ?? face, neutral: at(answer.neutral), smile: at(answer.smile) }
  }

  // A full batch shrinks from eight to at most four distinct views. Keep expressions
  // throughout the tournament even when the best identity and outfit views differ.
  while (views.length > 8) {
    const next = new Set<View>()
    for (let i = 0; i < views.length; i += 8) {
      const batch = views.slice(i, i + 8)
      if (batch.length <= 4) { batch.forEach(v => next.add(v)); continue }
      const selected = await choose(batch)
      if (selected) for (const view of [selected.face, selected.body, selected.neutral, selected.smile]) if (view) next.add(view)
    }
    views = [...next]
  }
  const selected = views.length ? await choose(views) : undefined
  if (!selected) throw new Error("Add a photo or video with a clear face.")
  return selected
}

export async function collectViews(
  client: Client, store: CanvasStore, project: string, name: string, raws: string[],
  ask: Ask, status: (s: string) => void, signal: AbortSignal,
): Promise<{ head: string; wide: string; expressions: string[]; evidence: ViewEvidence[] }> {
  const send = (file: File) => moveBytes(client, file, signal, () => {}, () => {}, project)
  const candidates = new Map<string, View>()
  const seen = new Set<string>()
  // Freeze file identities before the first await. A rename or another take arriving
  // while seeking the first video must not change which later file the VLM sees.
  const inputs = raws.map(raw => ({ raw, media: store.fileOf(raw.slice(1, -1), name) }))
  for (const { raw, media } of inputs) {
    signal.throwIfAborted()
    if (media?.field === "audio") continue
    if (!media || media.absent) throw new Error("Missing source " + raw)
    const source = "sha256:" + hexOf(media.sha256)
    if (seen.has(source)) continue
    seen.add(source)
    const path = client.file(project, media.path)
    if (media.field === "image") {
      candidates.set(source, { digest: source, source, load: async () => {
        const response = await client.transport.fetch(path, { signal })
        if (!response.ok) throw new Error("Cannot open " + raw)
        return createImageBitmap(await response.blob())
      } })
    } else if (media.field === "video") {
      status("Examining video frames")
      await withClip(client, path, signal, async (duration, read) => {
        for (const fraction of [0.15, 0.5, 0.85]) {
          const time = duration * fraction
          let frame: ImageBitmap
          try { frame = await read(time) }
          catch (error) {
            if (error instanceof UnreadableFrame) continue
            throw error
          }
          try {
            const digest = await send(await pixels(frame, [0, 0, frame.width, frame.height], 1024))
            const load = () => withClip(client, path, signal, (_, seek) => seek(time))
            if (!candidates.has(digest)) candidates.set(digest, { digest, source, time, load })
          } finally { frame.close() }
        }
      }).catch(error => {
        if (!(error instanceof UnreadableFrame)) throw error
      })
    }
  }
  const { face, body, neutral, smile } = await selectViews([...candidates.values()], ask)
  const evidence: ViewEvidence[] = []
  const observed = new Map<string, string>()
  let head = "", wide = body.time === undefined ? body.digest : undefined
  // At most three native crops. Classify the actual face rather than assigning the
  // same expression twice if two roles pointed to one view. Never resample a crop.
  for (const view of new Set([face, neutral, smile])) {
    if (!view) continue
    const role = view === neutral && view !== smile ? "neutral" : view === smile && view !== neutral ? "smile" : undefined
    if (role && observed.has(role)) continue
    const answer = parseReply(await ask([view.digest], locate, "Locating the face"))
    if (answer?.people !== 1) {
      if (view === body && typeof answer?.people === "number" && answer.people > 1) {
        throw new Error("Choose a wider view with only one person.")
      }
      continue
    }
    let frame: ImageBitmap
    try { frame = await view.load() }
    catch (error) {
      if (error instanceof UnreadableFrame) continue
      throw error
    }
    try {
      const box = headBox(answer.head, frame.width, frame.height)
      if (!box) continue
      const digest = await send(await pixels(frame, box))
      const { source, time } = view
      if (!head) {
        head = digest
        evidence.push({ role: "head", source, time, box, digest })
      }
      const expression = typeof answer.expression === "string" ? answer.expression.trim().toLowerCase() : role
      if ((expression === "neutral" || expression === "smile") && !observed.has(expression)) {
        observed.set(expression, digest)
        evidence.push({ role: expression, source, time, box, digest })
      }
      if (view === body && time !== undefined) wide = await send(await pixels(frame, [0, 0, frame.width, frame.height]))
    } finally { frame.close() }
  }
  if (!head) throw new Error("No reliable head crop. Add a closer portrait of one person.")
  if (!wide) {
    const frame = await body.load()
    try { wide = await send(await pixels(frame, [0, 0, frame.width, frame.height])) }
    finally { frame.close() }
  }
  evidence.push({ role: "wide", source: body.source, time: body.time, digest: wide })
  const expressions = [...new Set([observed.get("neutral"), observed.get("smile")])]
    .filter((digest): digest is string => !!digest && digest !== head)
  return { head, wide, expressions, evidence }
}

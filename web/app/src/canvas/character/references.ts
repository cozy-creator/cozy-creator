import type { Client } from "../../api/client"
import { moveBytes } from "../../api/upload"
import type { CanvasStore } from "../CanvasStore"
import { hexOf } from "../shown"

type Ask = (images: string[], prompt: string, task: string) => Promise<string>
type View = { digest: string; source: string; load: () => Promise<ImageBitmap> }

// Sample the interior of a clip. Read the exact selected frame again at source
// resolution after the visual model has ranked the candidates.
async function clipFrame(client: Client, path: string, fraction: number, signal: AbortSignal) {
  const held = await client.transport.media(path)
  const video = document.createElement("video")
  video.muted = true
  const wait = (type: "loadedmetadata" | "seeked", start: () => void) => new Promise<void>((resolve, reject) => {
    signal.throwIfAborted()
    const clean = () => {
      video.removeEventListener(type, done)
      video.removeEventListener("error", fail)
      signal.removeEventListener("abort", fail)
    }
    const done = () => { clean(); resolve() }
    const fail = () => { clean(); reject(signal.reason ?? new Error("Could not read this video frame.")) }
    video.addEventListener(type, done)
    video.addEventListener("error", fail)
    signal.addEventListener("abort", fail)
    try { start() } catch (e) { clean(); reject(e) }
  })
  try {
    await wait("loadedmetadata", () => held.show(video))
    if (!Number.isFinite(video.duration) || video.duration <= 0) throw new Error("Clip has no usable duration.")
    await wait("seeked", () => { video.currentTime = video.duration * fraction })
    return await createImageBitmap(video)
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
  if (!Array.isArray(bounds) || bounds.length !== 4 ||
      bounds.some((v) => !Number.isFinite(v) || v < 0 || v > 1000)) throw new Error("No reliable head crop in these references.")
  const [l, t, r, b] = bounds.map((v, i) => v / 1000 * (i % 2 ? h : w))
  const pad = Math.round(Math.max(r - l, b - t) * 0.12)
  const x = Math.max(0, Math.floor(l) - pad), y = Math.max(0, Math.floor(t) - pad)
  if (r - l < 48 || b - t < 48) throw new Error("The face is too small. Add a closer portrait.")
  return [x, y, Math.min(w, Math.ceil(r) + pad) - x, Math.min(h, Math.ceil(b) + pad) - y]
}

export async function collectViews(
  client: Client, store: CanvasStore, project: string, name: string, raws: string[],
  ask: Ask, status: (s: string) => void, signal: AbortSignal,
): Promise<string[]> {
  const send = (file: File) => moveBytes(client, file, signal, () => {}, () => {}, project)
  const candidates: View[] = []
  const seen = new Set<string>()
  for (const raw of raws) {
    signal.throwIfAborted()
    const media = store.fileOf(raw.slice(1, -1), name)
    if (!media || media.absent) throw new Error("Missing source " + raw)
    const source = "sha256:" + hexOf(media.sha256)
    if (seen.has(source)) continue
    seen.add(source)
    const path = client.file(project, media.path)
    if (media.field === "image") {
      candidates.push({ digest: source, source, load: async () => {
        const response = await client.transport.fetch(path, { signal })
        if (!response.ok) throw new Error("Cannot open " + raw)
        return createImageBitmap(await response.blob())
      } })
    } else if (media.field === "video") {
      status("Examining video frames")
      for (const fraction of [0.15, 0.5, 0.85]) {
        const load = () => clipFrame(client, path, fraction, signal)
        const frame = await load()
        try {
          const digest = await send(await pixels(frame, [0, 0, frame.width, frame.height], 1024))
          candidates.push({ digest, source, load })
        } finally { frame.close() }
      }
    }
  }
  if (!candidates.length) throw new Error("Add a photo or video with a clear face.")
  let views = candidates
  // Reduce in batches so adding many files never truncates a person's references.
  while (views.length > 1) {
    const winners: View[] = []
    for (let i = 0; i < views.length; i += 8) {
      const batch = views.slice(i, i + 8)
      if (batch.length === 1) { winners.push(batch[0]); continue }
      const answer = await ask(batch.map((v) => v.digest),
        'These are views of a character, numbered from 1. Choose the clearest single-person face (sharp, unobstructed, useful detail) and the widest view of that same person showing clothing. If identity or person is ambiguous use 0 for both. Output only JSON {"face":1,"body":2}.', "Selecting clear references")
      const choice = parseReply(answer)
      const at = (key: string) => {
        const n = choice[key]
        if (typeof n !== "number" || !Number.isInteger(n) || !batch[n - 1]) throw new Error("Choose clear sources of one character.")
        return batch[n - 1]
      }
      winners.push(at("face"), at("body"))
    }
    views = winners
    if (views.length === 2) break
  }
  const head = views[0], wide = views.at(-1)!
  const box = parseReply(await ask([head.digest],
    'Locate the most prominent person. Give the tight bounding box around the whole head, including all hair and chin but not the shoulders. Coordinates are normalized from 0 to 1000 relative to image width and height. Output only this JSON: {"people":1,"head":[x_min,y_min,x_max,y_max]}. Count all prominent people. If none set head to null.',
    "Locating the face"))
  if (box.people !== 1) throw new Error("Choose a portrait with one clear face.")
  const native = await head.load()
  try {
    const detail = await send(await pixels(native, headBox(box.head, native.width, native.height)))
    let full = wide.digest
    if (wide.source !== wide.digest) {
      const frame = wide === head ? native : await wide.load()
      try { full = await send(await pixels(frame, [0, 0, frame.width, frame.height])) }
      finally { if (frame !== native) frame.close() }
    }
    return [detail, full, ...new Set([head.source, wide.source])]
  } finally { native.close() }
}

function parseReply(text: string): Record<string, unknown> {
  const raw = text.match(/\{[^{}]*\}/g)
  if (raw?.length !== 1) throw new Error("Could not identify the character. Try a clearer portrait.")
  return JSON.parse(raw[0])
}

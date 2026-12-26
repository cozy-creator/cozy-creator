import type { CSSProperties } from "react"
import type { CropRect } from "./cropMath"
import { pictureSize } from "./pictureSize"
import { hexOf } from "./shown"

/** What this page draws a file from while Calcifer doesn't have it, and for as long after as the tab has it: one a person dropped, or a crop
 *  being saved. It's all in the page's memory: a dropped file is read where the person has it, never copied. */
export interface PageFile {
  /** Its picture: a dropped picture itself, or one frame of a dropped video, small. Not said while it's being made; null, there's none to be had
   *  here, and Calcifer's is drawn once it has the file. */
  picture?: string | null
  /** The file `picture` is the address of. */
  file?: Blob
  /** What a dropped video or sound plays from: the file itself. */
  plays?: string
  /** No file of its own yet: drawn from this one of the project's, take `number`'s. */
  of?: { readonly sha256: string; readonly path: string; readonly number: number }
  /** Only this much of it. */
  rect?: CropRect
  /** The take Calcifer made of it, which may be numbered otherwise than its box said until then: it counts discarded ones too. */
  take?: number
}

/** Those that are only in this page's memory, as what's pasted is: Calcifer's are drawn once it has them, and these are let go. */
export const inMemory = new WeakSet<Blob>()

const HERE = "page:"
/** Whether only this page has it: Calcifer knows no file by this name. */
export const onlyHere = (sha256: string | null | undefined) => Boolean(sha256?.startsWith(HERE))

/** The files a project's page has itself, each by the `sha256` its box says: a name of the page's own until it's saved, then its real one too. */
export class PageFiles {
  private held = new Map<string, PageFile>()

  add(file: PageFile): string {
    const name = HERE + crypto.randomUUID()
    this.held.set(name, file)
    return name
  }

  get(sha256: string | undefined): PageFile | undefined {
    return sha256 ? this.held.get(hexOf(sha256)) : undefined
  }

  /** Whether it's drawn from here, or will be in a moment. */
  drawn(sha256: string | undefined): boolean {
    const file = this.get(sha256)
    return Boolean(file) && file!.picture !== null
  }

  /** Whether what it's drawn from is only in the page's memory. */
  onlyInMemory(sha256: string): boolean {
    const file = this.get(sha256)?.file
    return Boolean(file && inMemory.has(file))
  }

  /** Calcifer has `name` too now, as `sha256`: it's still drawn from here, so nothing on the screen changes. */
  saved(name: string, sha256: string) {
    const file = this.held.get(name)
    if (!file) return
    file.picture ??= null
    for (const cut of this.held.values()) if (cut.of?.sha256 === name) cut.of = { ...cut.of, sha256: hexOf(sha256) }
    if (!this.held.has(hexOf(sha256))) this.held.set(hexOf(sha256), file)
  }

  /** No longer to be drawn from here: it can't be read any more, as when it's moved or deleted. The names it went by. */
  drop(sha256: string): string[] {
    const gone = this.get(sha256)
    if (!gone) return []
    letGo(gone)
    const names = [...this.held].flatMap(([name, file]) => (file === gone ? [name] : []))
    for (const name of names) this.held.delete(name)
    return names
  }

  clear() {
    for (const file of this.held.values()) letGo(file)
    this.held.clear()
  }
}

export function letGo({ picture, plays }: PageFile) {
  for (const url of [picture, plays]) if (url?.startsWith("blob:")) URL.revokeObjectURL(url)
}

/** An image so that only `rect` of it fills its place. */
export const cutStyle = (rect: CropRect): CSSProperties => ({
  position: "absolute",
  maxWidth: "none",
  objectFit: "fill",
  width: `${100 / rect.w}%`,
  height: `${100 / rect.h}%`,
  left: `${(-100 * rect.x) / rect.w}%`,
  top: `${(-100 * rect.y) / rect.h}%`,
})

/** A dropped file as read here: its shape, which its box has from the start, and what it's drawn from. */
export interface Read {
  file: PageFile
  width?: number
  height?: number
  duration_ms?: number
  /** Until a video's picture is in `file`. */
  picturing?: Promise<void>
}

/** How long a drop waits for a shape its file's first bytes don't say. */
const SHAPE_MS = 1500
/** Where a video's picture may come from, and how much its luma must spread not to be black or flat: as Calcifer picks its poster (thumbs.rs). */
const STILL_AT = [0.2, 0.35, 0.5, 0.65, 0.8]
const FLAT = 12
const STILL_WIDTH = 512

export async function readDropped(dropped: File, media: string): Promise<Read> {
  if (media !== "image" && media !== "video" && media !== "audio") return { file: { picture: null } }
  const url = URL.createObjectURL(dropped)
  if (media === "audio") return { file: { picture: null, plays: url } }
  if (media === "image") {
    const size = (await pictureSize(dropped).catch(() => null)) ?? (await soon(decodedSize(url)))
    return size ? { file: { picture: url, file: dropped }, ...size } : unknown(url)
  }
  const video = document.createElement("video")
  Object.assign(video, { muted: true, playsInline: true, preload: "auto", src: url })
  if (!(await soon(when(video, "loadedmetadata"))) || !video.videoWidth) {
    video.removeAttribute("src")
    return unknown(url)
  }
  const file: PageFile = { plays: url }
  const picturing = stillOf(video).catch(() => null).then((still) => {
    if (file.picture === undefined) file.picture = still
    video.removeAttribute("src")
    video.load()
  })
  const { videoWidth: width, videoHeight: height, duration } = video
  return { file, width, height, duration_ms: Number.isFinite(duration) ? Math.round(duration * 1000) : undefined, picturing }
}

/** Not one this browser draws: Calcifer makes its picture. */
function unknown(url: string): Read {
  URL.revokeObjectURL(url)
  return { file: { picture: null } }
}

const soon = <T>(work: Promise<T>) => Promise.race([work, new Promise<undefined>((done) => setTimeout(done, SHAPE_MS))]).catch(() => undefined)

async function decodedSize(url: string) {
  const image = new Image()
  image.src = url
  await image.decode()
  return { width: image.naturalWidth, height: image.naturalHeight }
}

function when(video: HTMLVideoElement, event: "loadedmetadata" | "seeked"): Promise<true> {
  return new Promise((done, failed) => {
    video.addEventListener(event, () => done(true), { once: true })
    video.addEventListener("error", () => failed(video.error), { once: true })
  })
}

async function stillOf(video: HTMLVideoElement): Promise<string | null> {
  const seconds = Number.isFinite(video.duration) ? video.duration : 0
  const small = document.createElement("canvas")
  small.width = 64
  small.height = 36
  const look = small.getContext("2d", { willReadFrequently: true })!
  let best = { spread: -1, at: 0 }
  const seek = async (at: number) => {
    const there = when(video, "seeked")
    video.currentTime = at
    await there
  }
  for (const part of STILL_AT) {
    const at = Math.max(0, Math.min(seconds * part, seconds - 0.25))
    await seek(at)
    look.drawImage(video, 0, 0, small.width, small.height)
    const spread = spreadOf(look.getImageData(0, 0, small.width, small.height).data)
    if (spread > best.spread) best = { spread, at }
    if (spread >= FLAT) break
  }
  if (video.currentTime !== best.at) await seek(best.at)
  const canvas = document.createElement("canvas")
  canvas.width = Math.min(STILL_WIDTH, video.videoWidth)
  canvas.height = Math.max(1, Math.round((canvas.width * video.videoHeight) / video.videoWidth))
  canvas.getContext("2d")!.drawImage(video, 0, 0, canvas.width, canvas.height)
  // Text in the page's own memory, no blob.
  return canvas.toDataURL("image/jpeg", 0.85)
}

function spreadOf(pixels: Uint8ClampedArray): number {
  let sum = 0, squares = 0
  const count = pixels.length / 4
  for (let i = 0; i < pixels.length; i += 4) {
    const luma = 0.299 * pixels[i] + 0.587 * pixels[i + 1] + 0.114 * pixels[i + 2]
    sum += luma
    squares += luma * luma
  }
  return Math.sqrt(Math.max(0, squares / count - (sum / count) ** 2))
}

import { Texture, type TextureSource, VideoSource } from "pixi.js"
import type { Client } from "../../api/client"
import { pictureAt } from "../../api/kept"
import { type Latent as Picture, type LatentWatch, watchLatent } from "../../api/latents"
import { type Asking, asking, heldPreview } from "../../api/thumbs"
import type { HeldMedia } from "../../api/transport"

export type MediaSource =
  | { kind: "thumb"; sha256: string; width?: number }
  | { kind: "file"; sha256: string; path: string }
  | { kind: "output"; run: number | string; output: string; index: number; rev?: number }
  | { kind: "local"; url: string; file?: Blob }
/** `width`: the texture width wanted (a power of two, at least 256; thumbnails support up to 2048 via `?w=`). */
export interface MediaRequest { source: MediaSource; width: number }
export interface MediaHandle { readonly texture?: Texture; readonly failed: boolean; readonly aspect?: number; release(): void }
export interface LatentHandle {
  readonly texture?: Texture
  /** The run says its newest preview is `number`: a newer one than shown is asked for now, not at the next poll. */
  newest(number: number): void
  release(): void
}
export interface VideoHandle { readonly texture?: Texture; release(): void }

/** Every picture in view is asked for at once (cl-982, cl-1018), at low priority: the browser queues them on its own connections, and the
 *  page's own requests go first. The bound only keeps a 5,000-card view from holding thousands of decodes at once. */
const LOADS = 64
const MIB = 1024 * 1024
/** Soft: pinned textures are never evicted, so a view of 5,000 cards may pass it. Unpinned ones go oldest first past either bound. */
const BUDGET_BYTES = 768 * MIB
const UNPINNED_BYTES = 256 * MIB

interface Entry {
  key: string
  request: MediaRequest
  pins: number
  listeners: Set<() => void>
  texture?: Texture
  bytes: number
  aspect?: number
  failed: boolean
  loading?: AbortController
  /** A file's asking (`asking`): it says when it's asked for again. */
  asked?: Asking
  waiting: boolean
}
interface Latent { run: number; pins: number; listeners: Set<() => void>; texture?: Texture; watch: LatentWatch; decoding: number }

/** A texture and the ImageBitmap it was made from: Pixi forgets a bitmap on destroy without closing it. */
function drop(texture: Texture | undefined) {
  if (!texture) return
  const pixels = texture.source.resource
  texture.destroy(true)
  if (pixels instanceof ImageBitmap) pixels.close()
}

/** Width and height from an image's header, for the formats Calcifer serves: null when it can't tell. */
export function naturalSize(bytes: Uint8Array): { width: number; height: number } | null {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const at = (i: number, text: string) => [...text].every((c, n) => bytes[i + n] === c.charCodeAt(0))
  if (bytes.length >= 24 && at(1, "PNG") && at(12, "IHDR")) return { width: view.getUint32(16), height: view.getUint32(20) }
  if (bytes.length >= 10 && at(0, "GIF8")) return { width: view.getUint16(6, true), height: view.getUint16(8, true) }
  if (bytes.length >= 32 && at(0, "RIFF") && at(8, "WEBP")) {
    if (at(12, "VP8X")) return { width: 1 + (view.getUint32(24, true) & 0xffffff), height: 1 + (view.getUint32(27, true) & 0xffffff) }
    if (at(12, "VP8L")) { const b = view.getUint32(21, true); return { width: 1 + (b & 0x3fff), height: 1 + ((b >> 14) & 0x3fff) } }
    if (at(12, "VP8 ")) return { width: view.getUint16(26, true) & 0x3fff, height: view.getUint16(28, true) & 0x3fff }
  }
  if (bytes[0] === 0xff && bytes[1] === 0xd8) {
    for (let i = 2; i + 9 < bytes.length;) {
      if (bytes[i] !== 0xff) return null
      const marker = bytes[i + 1]
      if (marker === 0xd8 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) { i += 2; continue }
      // A start of frame (not DHT, JPG or DAC) holds the size; the first one is the image's.
      if (marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc) return { height: view.getUint16(i + 5), width: view.getUint16(i + 7) }
      i += 2 + view.getUint16(i + 2)
    }
  }
  return null
}

/**
 * A project's pictures as GPU textures: fetched through the page's transport, decoded once at the size drawn, shared by source and width,
 * kept while any card holds them and then least recently used. Each texture's ImageBitmap stays as its source so a lost WebGL context
 * re-uploads it (its bytes are `textureBytes`: 256×144 is 144 KiB). Nothing enters Pixi's global caches; `destroy` leaves nothing behind.
 */
export class Media {
  private entries = new Map<string, Entry>()
  /** Unpinned entries with textures, oldest release first. */
  private unpinned = new Map<string, Entry>()
  private latents = new Map<number, Latent>()
  private videos = new Set<{ stop(): void; pause(): void; resume(): void }>()
  private active = 0
  private bytes = 0
  private unpinnedBytes = 0
  private visible = true
  private stopped = false
  private framed = false
  private owedFull = false
  private owedPaint = false
  private upload: ((source: TextureSource) => boolean) | null = null
  /** Pictures landed while others were still on their way: told together, one frame for all of them (cl-1018). */
  private landed = new Set<Entry>()
  private soon?: ReturnType<typeof setTimeout>

  constructor(private o: { client: Client; project: string; changed(): void; paintOnly?(): void }) {}

  /** On WebGL, upload decoded ImageBitmaps immediately and close the CPU copy (the 2D backend keeps bitmaps). */
  setUploader(upload: ((source: TextureSource) => boolean) | null) {
    this.upload = upload
    if (!upload || this.stopped) return
    for (const entry of this.entries.values()) this.releaseBitmap(entry.texture)
    for (const latent of this.latents.values()) this.releaseBitmap(latent.texture)
  }

  private releaseBitmap(texture: Texture | undefined) {
    if (!texture || !this.upload) return
    const pixels = texture.source.resource
    if (!(pixels instanceof ImageBitmap)) return
    try {
      if (this.upload(texture.source)) {
        // Media owns GPU texture lifetime via evict()/destroy(); prevent Pixi's GCSystem from
        // unloading a texture after its CPU ImageBitmap has been closed.
        texture.source.autoGarbageCollect = false
        texture.source.resource = null as unknown as ImageBitmap
        pixels.close()
      }
    } catch {
      // Context lost or upload refused: keep the bitmap intact.
    }
  }

  private makeTexture(bitmap: ImageBitmap): Texture {
    const texture = Texture.from(bitmap, true)
    this.releaseBitmap(texture)
    return texture
  }

  acquire(request: MediaRequest, onChange: () => void): MediaHandle {
    const key = JSON.stringify([request.source, request.width])
    let entry = this.entries.get(key)
    if (!entry) this.entries.set(key, (entry = { key, request, pins: 0, listeners: new Set(), bytes: 0, failed: false, waiting: false }))
    const held = entry
    if (this.unpinned.delete(key)) this.unpinnedBytes -= held.bytes
    held.pins++
    held.listeners.add(onChange)
    // An import's own bytes are already here: decoded at once, as it's dropped. A fetch waits for the frame being built to go out.
    if (request.source.kind === "local" && !held.texture && !held.loading && !held.waiting && !held.failed && this.visible && !this.stopped && this.active < LOADS) void this.load(held)
    else this.pumpSoon()
    let released = false
    return {
      get texture() { return held.texture },
      get failed() { return held.failed },
      get aspect() { return held.aspect },
      release: () => {
        if (released) return
        released = true
        held.listeners.delete(onChange)
        if (--held.pins) return
        if (!held.texture) this.discard(held)
        else { this.unpinned.set(held.key, held); this.unpinnedBytes += held.bytes; this.evict() }
      },
    }
  }

  /** The run's newest picture of what it's making while held and seen, asked of Calcifer once for it and Focus (`watchLatent`). */
  latent(run: number, onChange: () => void): LatentHandle {
    let latent = this.latents.get(run)
    if (!latent) {
      const fresh: Latent = { run, pins: 0, listeners: new Set(), decoding: 0, watch: watchLatent(this.o.client, this.o.project, run, (picture) => void this.drawLatent(fresh, picture)) }
      this.latents.set(run, (latent = fresh))
    }
    const held = latent
    held.pins++
    held.listeners.add(onChange)
    if (held.pins === 1) held.watch.wanted(this.visible && !this.stopped)
    let released = false
    return {
      get texture() { return held.texture },
      newest: (number: number) => {
        if (!released) held.watch.newest(number)
      },
      release: () => {
        if (released) return
        released = true
        held.listeners.delete(onChange)
        if (--held.pins) return
        this.dropLatent(held)
      },
    }
  }

  /** A video's hover preview, silent and looping, made by Calcifer as its file landed: the texture appears with its first decoded frame. One
   *  asked for before it's made waits for it (`heldPreview`). */
  video(sha256: string, onChange: () => void): VideoHandle {
    const element = document.createElement("video")
    Object.assign(element, { muted: true, loop: true, playsInline: true, disablePictureInPicture: true, preload: "auto" })
    let texture: Texture | undefined, frame = 0, stopped = false
    // Its URL, asked of Calcifer in pieces: looping, it holds no connection (cl-1220).
    let bytes: HeldMedia | undefined
    // Each decoded frame where the browser says so (requestVideoFrameCallback), else each animation frame while it's held.
    const framed = "requestVideoFrameCallback" in element
    const cancelFrame = () => {
      if (!frame) return
      if (framed) element.cancelVideoFrameCallback(frame)
      else cancelAnimationFrame(frame)
      frame = 0
    }
    const next = () => {
      cancelFrame()
      if (stopped) return
      frame = framed ? element.requestVideoFrameCallback(shown) : requestAnimationFrame(shown)
    }
    const shown = () => {
      frame = 0
      if (stopped) return
      if (!element.videoWidth) return next()
      if (!texture) {
        const source = new VideoSource({ resource: element, autoLoad: false, autoPlay: false })
        source.autoUpdate = false
        texture = new Texture({ source })
      } else texture.source.update()
      this.tell(onChange, true)
      next()
    }
    const asking = heldPreview(this.o.client.transport, this.o.project, sha256, this.o.client.preview(this.o.project, sha256), (held) => {
      if (stopped) return held.release()
      // The new shown first, so the one let go is no longer this element's (cl-1314).
      held.show(element)
      bytes?.release()
      bytes = held
      next()
      if (this.visible) element.play().catch(() => {})
    })
    element.addEventListener("error", () => {
      if (stopped || element.error?.code === MediaError.MEDIA_ERR_NETWORK) return
      bytes?.release()
      bytes = undefined
      asking.failed()
    })
    const control = {
      stop: () => {
        stopped = true
        asking.stop()
        cancelFrame()
        element.pause()
        element.removeAttribute("src")
        element.load()
        bytes?.release()
        bytes = undefined
        texture?.destroy(true)
        texture = undefined
        this.videos.delete(control)
      },
      pause: () => element.pause(),
      resume: () => { if (element.src) element.play().catch(() => {}) },
    }
    this.videos.add(control)
    return { get texture() { return texture }, release: control.stop }
  }

  setVisible(visible: boolean) {
    if (this.visible === visible || this.stopped) return
    this.visible = visible
    if (visible) {
      for (const latent of this.latents.values()) latent.watch.wanted(true)
      for (const video of this.videos) video.resume()
      this.pump()
      return
    }
    // A wait that ends while it's hidden asks nothing: `pump` waits for it to be seen again.
    for (const entry of this.entries.values()) entry.loading?.abort()
    for (const latent of this.latents.values()) latent.watch.wanted(false)
    for (const video of this.videos) video.pause()
  }

  /** What it holds, in the names the cells read (the old cache's): `unusedBytes` is what no card holds, kept within `unusedTargetBytes`. */
  stats() {
    let textures = 0, pinnedTextures = 0, pinnedBytes = 0, failed = 0, queued = 0
    for (const entry of this.entries.values()) {
      if (entry.texture) textures++
      if (entry.pins && entry.texture) pinnedTextures++
      if (entry.pins) pinnedBytes += entry.bytes
      if (entry.failed) failed++
      else if (entry.pins && !entry.texture && !entry.loading) queued++
    }
    return { textures, pinnedTextures, textureBytes: this.bytes, pinnedBytes, unusedBytes: this.unpinnedBytes, unusedTargetBytes: UNPINNED_BYTES, loading: this.active, failed, queued }
  }

  destroy() {
    this.stopped = true
    clearTimeout(this.soon)
    this.landed.clear()
    for (const entry of [...this.entries.values()]) this.discard(entry)
    for (const latent of [...this.latents.values()]) this.dropLatent(latent)
    for (const video of [...this.videos]) video.stop()
  }

  /** `onChange` now, and the canvas told once this frame: a texture's arrival is drawn in the frame it lands in, every other arrival with it. */
  private tell(onChange: () => void, paintOnly = false) {
    try { onChange() } catch { /* one card's failure is its own */ }
    if (this.framed) {
      if (paintOnly) this.owedPaint = true
      else this.owedFull = true
      return
    }
    this.framed = true
    if (paintOnly && this.o.paintOnly) this.o.paintOnly()
    else this.o.changed()
    requestAnimationFrame(() => {
      this.framed = false
      if (!this.stopped && (this.owedFull || this.owedPaint)) {
        const full = this.owedFull
        this.owedFull = false
        this.owedPaint = false
        this.tell(() => {}, !full)
      }
    })
  }

  /** Notify landed textures immediately; `this.tell()` already coalesces redraws per animation frame. */
  private land() {
    if (!this.landed.size || this.stopped) return
    this.tellLanded()
  }

  private tellLanded() {
    const landed = [...this.landed]
    this.landed.clear()
    for (const entry of landed) if (this.entries.get(entry.key) === entry) for (const listener of [...entry.listeners]) this.tell(listener)
  }

  /** Loads asked for while a frame is being built start once it's out: 50 fetches begun inside the first frame were a sixth of it on a Mac
   *  (e2e 43794715946). */
  private pumpSoon() {
    if (this.soon) return
    this.soon = setTimeout(() => { this.soon = undefined; this.pump() }, 0)
  }

  private pump() {
    if (this.stopped || !this.visible) return
    for (const entry of this.entries.values()) {
      if (this.active >= LOADS) return
      // A file that failed is asked again when its asking says; a run's output or an import that failed, never.
      if (entry.pins && !entry.texture && !entry.loading && !entry.waiting && (!entry.failed || entry.asked)) void this.load(entry)
    }
  }

  private async load(entry: Entry) {
    const { source, width } = entry.request
    if ((source.kind === "thumb" || source.kind === "file") && !entry.asked) {
      // Its first ask goes through its asking, as every viewer's does: one another viewer gave up on says so at once.
      let readyNow = false
      let starting = true
      entry.waiting = true
      entry.asked = asking(this.o.project, source.sha256, this.path(source), () => {
        entry.waiting = false
        if (starting) readyNow = true
        else this.pump()
      }, () => {
        entry.failed = true
        this.landed.add(entry)
        this.land()
      })
      entry.asked.start()
      starting = false
      if (!readyNow) return
    }
    const asked = entry.asked
    const loading = (entry.loading = new AbortController())
    this.active++
    const live = () => !this.stopped && this.visible && !loading.signal.aborted && this.entries.get(entry.key) === entry && entry.pins > 0
    let bitmap: ImageBitmap | undefined
    try {
      if (source.kind === "local" && !source.file) {
        // A dropped video's still, or a crop: an address the page's files own, never let go here.
        const image = new Image()
        image.src = source.url
        try {
          await image.decode()
          if (!live()) return
          entry.aspect = image.naturalWidth / image.naturalHeight
          bitmap = await createImageBitmap(image, this.fit(image.naturalWidth, image.naturalHeight, width))
        } finally { image.removeAttribute("src") }
      } else {
        // A dropped picture is decoded from its file, beside the page: from an element, the page would stand still for it.
        const blob = source.kind === "local" ? source.file! : await this.fetched(source, { signal: loading.signal, priority: "low" })
        if (!live()) return
        if (!blob) {
          // Calcifer is still making it: waited for, not a failure.
          if (!asked) throw new Error("unavailable")
          entry.waiting = true
          asked.pending()
          return
        }
        // Camera JPEGs can be rotated by EXIF on decode, so only JPEGs skip header sizing;
        // generated WebP/PNG/GIF files decode in a single resized `createImageBitmap` pass.
        let size: { width: number; height: number } | null = null
        if (source.kind === "file" || source.kind === "local") {
          const head = new Uint8Array(await blob.slice(0, 64).arrayBuffer())
          if (!(head[0] === 0xff && head[1] === 0xd8)) size = naturalSize(head)
        } else {
          size = naturalSize(new Uint8Array(await blob.slice(0, 256 * 1024).arrayBuffer()))
        }
        if (!live()) return
        if (size) {
          entry.aspect = size.width / size.height
          bitmap = await createImageBitmap(blob, this.fit(size.width, size.height, width))
        } else {
          // An original, or a format whose header isn't read here: decoded whole for its size, then made the size drawn.
          const whole = await createImageBitmap(blob)
          try {
            entry.aspect = whole.width / whole.height
            const fit = this.fit(whole.width, whole.height, width)
            bitmap = fit.resizeWidth ? await createImageBitmap(whole, fit) : whole
          } finally {
            if (bitmap !== whole) whole.close()
          }
        }
      }
      if (!live()) return
      const bytes = bitmap.width * bitmap.height * 4
      entry.texture = this.makeTexture(bitmap)
      entry.bytes = bytes
      this.bytes += entry.bytes
      bitmap = undefined
      entry.failed = false
      asked?.shown()
      this.landed.add(entry)
      this.evict()
    } catch {
      if (!live()) return
      if (!asked) { entry.failed = true; this.landed.add(entry) }
      else { entry.waiting = true; asked.failed() }
    } finally {
      bitmap?.close()
      this.active--
      if (entry.loading === loading) entry.loading = undefined
      this.pump()
      this.land()
    }
  }

  /** A picture's bytes, null while Calcifer is still making it. A thumbnail is kept, named by its hash. */
  private async fetched(source: Exclude<MediaSource, { kind: "local" }>, init: RequestInit): Promise<Blob | null> {
    const { client, project } = this.o
    if (source.kind === "thumb") return pictureAt(client.transport, project, this.path(source), init)
    const response = await client.transport.fetch(this.path(source), init)
    if (response.ok && response.status !== 202) return response.blob()
    await response.body?.cancel()
    if (response.status === 202) return null
    throw new Error("unavailable")
  }

  /** `createImageBitmap` options for a picture `width`×`height` drawn `wanted` wide: made narrower in its one decode, never wider. */
  private fit(width: number, height: number, wanted: number): ImageBitmapOptions {
    if (width <= wanted) return {}
    return { resizeWidth: wanted, resizeHeight: Math.max(1, Math.round(wanted * height / width)), resizeQuality: "high" }
  }

  private path(source: Exclude<MediaSource, { kind: "local" }>): string {
    const { client, project } = this.o
    if (source.kind === "thumb") return client.thumb(project, source.sha256, source.width)
    if (source.kind === "file") return client.file(project, source.path)
    return client.output({ project, run: source.run }, source.output, source.index, source.rev)
  }

  private discard(entry: Entry) {
    this.entries.delete(entry.key)
    if (this.unpinned.delete(entry.key)) this.unpinnedBytes -= entry.bytes
    this.bytes -= entry.bytes
    entry.loading?.abort()
    entry.asked?.stop()
    drop(entry.texture)
    entry.texture = undefined
    entry.bytes = 0
    entry.listeners.clear()
  }

  private evict() {
    for (const entry of this.unpinned.values()) {
      if (this.bytes <= BUDGET_BYTES && this.unpinnedBytes <= UNPINNED_BYTES) return
      this.discard(entry)
    }
  }

  /** Each new latent picture its run's watch is told, decoded: the newest decode wins. */
  private async drawLatent(latent: Latent, picture: Picture) {
    const turn = ++latent.decoding
    let bitmap: ImageBitmap | undefined
    try {
      bitmap = await createImageBitmap(picture.blob)
      if (this.stopped || this.latents.get(latent.run) !== latent || latent.decoding !== turn) return
      drop(latent.texture)
      latent.texture = this.makeTexture(bitmap)
      bitmap = undefined
      for (const listener of [...latent.listeners]) this.tell(listener)
    } catch {
      // A preview is optional while the run's own result is still being made.
    } finally {
      bitmap?.close()
    }
  }

  private dropLatent(latent: Latent) {
    this.latents.delete(latent.run)
    latent.watch.stop()
    drop(latent.texture)
    latent.texture = undefined
    latent.listeners.clear()
  }
}

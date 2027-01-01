// The Edit played in the page, clip after clip, with no render: one `<video>` for the clip that's up and, while it plays, one that has the next
// ready, their files asked of Calcifer in pieces (cl-1220), there only while it's played or scrubbed. A frame shown stays when it lets go, drawn to a canvas, so a paused box holds no decoder and a hover opens nothing.
import type { Client } from "../../api/client"
import type { Playback } from "../../api/transport"
import { signal } from "../../ui/signal"
import { bindPlayerAudio } from "./audio"
import { clipAt, isStill, type Layout, type Placed } from "./model"

/** A pause or a scrub keeps its `<video>` and its file this long, for the next seek. */
const LET_GO_MS = 1500

/** A frame's middle: exact at the edit's rate, and nearest at any other. */
const timeOf = (place: Placed, frame: number, fps: number) => (place.in + (frame - place.at) + 0.5) / fps

/** One that follows another plays a little faster or slower until they're level, and seeks only when it's further off than this, in seconds: a seek
 *  takes longer than what it puts right (measured, cl-1913). */
const FAR = 0.5
/** So many frames can go by before it's noticed that a clip has begun. */
const PASSED = 4

/** What a frame kept of `clip` goes by. */
export const fileOf = (clip: Placed["clip"]) => clip.path ?? clip.sha256 ?? ""

/** A `<video>` that isn't up, with the file it holds and the second it stands at. */
interface Ahead {
  video: HTMLVideoElement
  playback: Playback | null
  path: string | null
  at: number
}

export class Preview {
  readonly frame = signal(0)
  readonly playing = signal(false)
  /** Which clip is up, by its index. */
  readonly showing = signal<number | null>(null)
  /** Its `<video>` is open. */
  readonly live = signal(false)
  /** The selected clip has a decoded frame, rather than only its `<video>` or metadata. */
  readonly ready = signal(false)
  /** What the canvas holds: which file, at which second. */
  readonly kept = signal<{ path: string; at: number } | null>(null)
  readonly failed = signal<string | null>(null)
  private client: Client
  private projectId: string | null
  private layout: Layout = { placed: [], frames: 0, scale: 1, width: 0 }
  private fps = 24
  private video: HTMLVideoElement | null = null
  private holder: HTMLElement | null = null
  private still: HTMLCanvasElement | null = null
  private playback: Playback | null = null
  private loaded: string | null = null
  private wanted: number | null = null
  private turn = 0
  private raf = 0
  private began = 0
  private letting: ReturnType<typeof setTimeout> | undefined
  /** Whatever's waiting for a file's metadata stops waiting. */
  private gaveUp: (() => void) | null = null
  /** The clip that plays after this one, at its first frame: at the seam it only has to start (cl-1948). */
  private ahead: Ahead | null = null
  private audioOff = new Map<HTMLVideoElement, () => void>()
  /** By a file's path, the address of the light copy that's played in its place; null while that is made. */
  private light = new Map<string, string | null>()

  /** The player whose playhead this one follows, silent: what lies over a film's own row (`coverOf`). */
  private lead: Preview | null

  constructor(client: Client, projectId: string | null, lead: Preview | null = null) {
    this.client = client
    this.projectId = projectId
    this.lead = lead
    lead?.frame.subscribe(this.keepUp)
    lead?.playing.subscribe(this.keepUp)
  }

  /** Shows what's due where the lead is. */
  private keepUp = () => {
    if (!this.lead || !this.holder) return
    const at = this.lead.frame.get()
    if (!this.lead.playing.get()) {
      if (this.playing.get()) this.pause()
      if (this.frame.get() !== at) this.seek(at)
      return
    }
    clearTimeout(this.letting)
    const place = clipAt(this.layout, at)
    if (!this.playing.get() || place !== this.place()) {
      this.playing.set(true)
      // Come upon in passing, it's there from its first picture, which is ready.
      if (place) return this.enter(place, at - place.at < PASSED ? place.at : at)
      void this.prepare(this.nextFrom(at))
      this.kept.set(null)
      this.ready.set(false)
      this.turn += 1
      this.wanted = null
      this.video?.pause()
      this.showing.set(null)
    }
    this.frame.set(at)
    const video = this.video
    if (!place || !video || !place.clip.path || isStill(place.clip) || this.wanted !== null || video.seeking || video.paused) return
    const late = timeOf(place, at, this.fps) - video.currentTime
    if (Math.abs(late) > FAR) video.currentTime = timeOf(place, at, this.fps)
    // A browser refuses to play slower than a sixteenth.
    else video.playbackRate = Math.abs(late) < 0.5 / this.fps ? 1 : Math.max(0.25, 1 + late * 2)
  }

  attach(holder: HTMLElement | null, still: HTMLCanvasElement | null) {
    this.holder = holder
    this.still = still
    if (!holder) this.stop()
    else if (this.lead) this.seek(this.lead.frame.get())
  }

  private element(holder: HTMLElement): HTMLVideoElement {
    const video = document.createElement("video")
    video.preload = "auto"
    video.playsInline = true
    if (this.lead) video.muted = true
    else this.audioOff.set(video, bindPlayerAudio(video))
    video.onseeked = () => this.seeked(video)
    video.onloadeddata = () => {
      this.blind(video)
      this.seeked(video)
    }
    video.onplaying = () => {
      this.seeked(video)
      const place = this.place()
      if (video === this.video && this.playing.get() && place) void this.prepare(this.following(place))
    }
    video.onended = () => {
      if (video !== this.video) return
      const place = this.place()
      if (this.playing.get() && place && !this.lead) this.after(place)
    }
    video.onerror = () => {
      if (video !== this.video) return
      // Bytes this browser can't decode, it can't. Bytes that didn't come are Calcifer's to fix by coming back.
      if (video.getAttribute("src") && video.error?.code !== MediaError.MEDIA_ERR_NETWORK) this.cant()
    }
    holder.append(video)
    return video
  }

  /** A browser that has the sound's format and not the picture's plays on without one, and calls it no error. */
  private blind(video: HTMLVideoElement) {
    if (video === this.video && !video.videoWidth && this.light.has(this.loaded ?? "")) this.cant()
  }

  private cant() {
    this.failed.set(this.light.get(this.place()?.clip.path ?? "") === null ? "This browser can't play it. Cozy is making a copy that it can" : "This browser can't play it")
  }

  /** `path` is played by `copy` from now on, null while that is made, undefined: by itself. What plays goes on as it is. */
  lighten(path: string, copy: string | null | undefined) {
    if (this.light.get(path) === copy) return
    if (copy === undefined) this.light.delete(path)
    else this.light.set(path, copy)
    const { video } = this, playing = this.playing.get(), open = this.loaded === path
    const blind = open && video && video.readyState >= HTMLMediaElement.HAVE_METADATA && !video.videoWidth
    // What's said of a clip stands as long as it's shown, though its video was let go.
    const failed = this.place()?.clip.path === path && Boolean(this.failed.get() !== null || blind)
    if (!this.holder || (!failed && (!open || playing))) return
    if (!copy) {
      if (failed) this.cant()
      return
    }
    const frame = this.frame.get()
    this.stop()
    this.failed.set(null)
    if (!playing) this.seek(frame)
    else if (this.lead) this.keepUp()
    else this.play()
  }

  private discard(video: HTMLVideoElement, playback: Playback | null) {
    playback?.stop()
    this.audioOff.get(video)?.()
    this.audioOff.delete(video)
    video.remove()
  }

  private following(place: Placed): Placed | undefined {
    return this.layout.placed.slice(place.index + 1).find((held) => held.frames > 0)
  }

  /** Has `next` ready in the other `<video>`. One that doesn't come is opened when it's its turn, which says why. */
  private async prepare(next: Placed | undefined) {
    const path = next?.clip.path
    if (!next || !path || isStill(next.clip) || !this.holder || !this.projectId) return
    const at = timeOf(next, next.at, this.fps)
    const ahead = (this.ahead ??= { video: this.element(this.holder), playback: null, path: null, at: Number.NaN })
    if (ahead.path === path && ahead.at === at) return
    ahead.video.style.visibility = "hidden"
    ahead.at = at
    if (ahead.path !== path) {
      ahead.playback?.stop()
      ahead.playback = null
      ahead.path = path
      const opened = await this.client.transport.play(this.addressOf(path, this.projectId), ahead.video).catch(() => null)
      if (this.ahead !== ahead || ahead.path !== path) return opened?.stop()
      ahead.playback = opened
    }
    // Before its header is in, that's where it starts.
    ahead.video.currentTime = ahead.at
  }

  /** Puts the `<video>` that was made ready up, if it holds `path` at `at`; the one that was up is the next to be made ready. */
  private swap(path: string, at: number) {
    const { ahead, video, playback, loaded } = this
    if (!ahead?.playback || ahead.path !== path || ahead.at !== at || ahead.video.error || ahead.video.readyState < HTMLMediaElement.HAVE_METADATA || !ahead.video.videoWidth) return
    if (video) {
      video.pause()
      video.style.visibility = "hidden"
    }
    this.ahead = video && { video, playback, path: loaded, at: Number.NaN }
    this.video = ahead.video
    this.playback = ahead.playback
    this.loaded = path
    ahead.video.style.visibility = ""
    this.seeked(ahead.video)
  }

  private addressOf(path: string, projectId: string): string {
    return path.startsWith("blob:") ? path : this.light.get(path) ?? this.client.file(projectId, path)
  }

  /** Which picture belongs at the playhead: a file, and its second. */
  private due(): string {
    const place = clipAt(this.layout, this.frame.get())
    if (!place) return this.layout.frames ? "black" : ""
    return `${fileOf(place.clip)} ${isStill(place.clip) ? "" : timeOf(place, this.frame.get(), this.fps)}`
  }

  /** The cut is `layout` now. With `at`, it's this frame of it that's shown: an end that's pulled, by the cut it makes and not the one before. */
  edit(layout: Layout, fps: number, at?: number) {
    if (at !== undefined) {
      this.layout = layout
      this.fps = fps
      return this.seek(at)
    }
    const was = this.due()
    this.layout = layout
    this.fps = fps
    const last = Math.max(0, layout.frames - 1)
    if (this.frame.get() > last) this.frame.set(last)
    if (!this.playing.get()) this.showing.set(clipAt(layout, this.frame.get())?.index ?? null)
    // Another cut has another picture there.
    if (!this.playing.get() && was && this.due() !== was) this.seek(this.frame.get())
  }

  private place(): Placed | undefined {
    return this.layout.placed[this.showing.get() ?? -1]
  }

  /** Shows this frame exactly, the playhead there at once. */
  seek(frame: number) {
    if (this.playing.get()) this.pause()
    this.keep()
    this.ready.set(false)
    const turn = ++this.turn
    this.wanted = null
    const at = Math.max(0, Math.min(Math.max(0, this.layout.frames - 1), frame))
    this.frame.set(at)
    const place = clipAt(this.layout, at)
    this.showing.set(place?.index ?? null)
    this.failed.set(null)
    clearTimeout(this.letting)
    // What was there before a gap doesn't stand in for what comes after it.
    if (!place) this.kept.set(null)
    if (!place?.clip.path || isStill(place.clip)) return this.letGoSoon()
    this.wanted = timeOf(place, at, this.fps)
    void this.load(place.clip.path).then((ready) => {
      if (!ready || turn !== this.turn) return
      if (this.video && !this.video.seeking && this.wanted !== null) this.video.currentTime = this.wanted
    })
  }

  toggle() {
    if (this.playing.get()) this.pause()
    else this.play()
  }

  /** From the playhead, or from the start once it's at the end. */
  play() {
    if (!this.layout.frames) return
    const from = this.frame.get() >= this.layout.frames - 1 ? 0 : this.frame.get()
    const place = clipAt(this.layout, from)
    const next = place ? undefined : this.nextFrom(from)
    if (!place && !next && from >= this.layout.frames - 1) return
    clearTimeout(this.letting)
    this.failed.set(null)
    this.playing.set(true)
    if (place) this.enter(place, from)
    else this.black(next, from)
  }

  private nextFrom = (frame: number) => this.layout.placed.find((held) => held.frames > 0 && held.at >= frame)

  /** The gap from `from` on, black and silent, until `next` begins, or the film ends. */
  private black(next: Placed | undefined, from: number) {
    this.kept.set(null)
    this.ready.set(false)
    this.turn += 1
    this.wanted = null
    this.video?.pause()
    this.showing.set(null)
    this.frame.set(from)
    void this.prepare(next)
    cancelAnimationFrame(this.raf)
    const began = performance.now()
    const count = () => {
      if (!this.playing.get()) return
      const frame = from + Math.floor(((performance.now() - began) / 1000) * this.fps)
      if (next && frame >= next.at) return this.enter(next, next.at)
      if (frame >= this.layout.frames) return this.ends()
      this.frame.set(frame)
      this.raf = requestAnimationFrame(count)
    }
    this.raf = requestAnimationFrame(count)
  }

  pause() {
    this.playing.set(false)
    this.turn += 1
    cancelAnimationFrame(this.raf)
    this.video?.pause()
    this.keep()
    this.letGoSoon()
  }

  /** The clip's frame, then on from there. A picture has only time to count. */
  private enter(place: Placed, frame: number) {
    // Replacing a video's source clears its drawable frame. Preserve it before
    // changing clips, including when the incoming clip needs network or a seek.
    this.keep()
    this.ready.set(false)
    const turn = ++this.turn
    this.showing.set(place.index)
    this.frame.set(frame)
    cancelAnimationFrame(this.raf)
    if (isStill(place.clip) || !place.clip.path) {
      this.video?.pause()
      this.wanted = null
      this.began = performance.now() - ((frame - place.at) / this.fps) * 1000
      this.raf = requestAnimationFrame(this.tick)
      void this.prepare(this.following(place))
      return
    }
    this.wanted = timeOf(place, frame, this.fps)
    this.swap(place.clip.path, this.wanted)
    void this.load(place.clip.path).then((ready) => {
      const video = this.video
      if (!ready || !video || turn !== this.turn) return
      if (this.wanted !== null && Math.abs(video.currentTime - this.wanted) > 1e-3) video.currentTime = this.wanted
      video.play().catch(() => {})
      this.raf = requestAnimationFrame(this.tick)
    })
  }

  private tick = () => {
    const place = this.place()
    if (!place || !this.playing.get() || this.lead) return
    const frame = isStill(place.clip) || !place.clip.path
      ? place.at + Math.floor(((performance.now() - this.began) / 1000) * this.fps)
      : place.at + Math.floor((this.video?.currentTime ?? 0) * this.fps + 1e-3) - place.in
    if (frame >= place.at + place.frames) return this.after(place)
    this.frame.set(Math.max(place.at, frame))
    this.raf = requestAnimationFrame(this.tick)
  }

  private after(place: Placed) {
    const next = this.following(place)
    if (next) return next.gap ? this.black(next, next.at - next.gap) : this.enter(next, next.at)
    // Another row goes on.
    if (this.layout.frames > place.at + place.frames) return this.black(undefined, place.at + place.frames)
    this.ends()
  }

  private ends() {
    this.frame.set(Math.max(0, this.layout.frames - 1))
    this.pause()
  }

  /** This file in the `<video>` (Transport.play): false if it was let go while it came, or can't be played. */
  private async load(path: string): Promise<boolean> {
    if (!this.holder || !this.projectId) return false
    this.live.set(true)
    const video = (this.video ??= this.element(this.holder))
    // One that failed is opened again, which says so again, or plays it by now.
    if (this.loaded !== path || video.error) {
      this.playback?.stop()
      this.playback = null
      this.loaded = path
      const opened = await this.client.transport.play(this.addressOf(path, this.projectId), video).catch(() => null)
      if (!opened) return false
      if (this.loaded !== path || this.video !== video) {
        opened.stop()
        return false
      }
      this.playback = opened
    }
    if (video.readyState >= HTMLMediaElement.HAVE_METADATA) {
      // Open already, and played or moved again: what was said of it was taken back.
      this.blind(video)
      return true
    }
    return new Promise((done) => {
      const settle = (ready: boolean) => {
        video.removeEventListener("loadedmetadata", yes)
        video.removeEventListener("error", no)
        this.gaveUp = null
        done(ready)
      }
      const yes = () => settle(true)
      const no = () => settle(false)
      this.gaveUp?.()
      this.gaveUp = no
      video.addEventListener("loadedmetadata", yes)
      video.addEventListener("error", no)
    })
  }

  private seeked(video: HTMLVideoElement) {
    if (video !== this.video || !this.holder || video.seeking || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return
    const place = this.place()
    if (!place || isStill(place.clip) || place.clip.path !== this.loaded) return
    if (this.wanted !== null && Math.abs(video.currentTime - this.wanted) > 1e-3) {
      // The hand is further on already: what it passed is shown on the way.
      if (!this.playing.get() && this.still && video.videoWidth && this.drawStill(this.still, video, video.videoWidth, video.videoHeight)) this.kept.set({ path: this.loaded!, at: video.currentTime })
      video.currentTime = this.wanted
      return
    }
    this.wanted = null
    this.ready.set(true)
    this.keep()
    if (!this.playing.get()) this.letGoSoon()
  }

  private drawStill(still: HTMLCanvasElement, source: HTMLVideoElement | HTMLImageElement, sourceW: number, sourceH: number): boolean {
    const context = still.getContext("2d")
    if (!context) return false
    const dpr = Math.min(2, window.devicePixelRatio || 1)
    const box = (still.clientWidth > 0 && still.clientHeight > 0 ? still : this.holder)?.getBoundingClientRect()
    let targetW = sourceW
    let targetH = sourceH
    if (box && box.width > 0 && box.height > 0) {
      const maxW = Math.max(1, Math.round(box.width * dpr))
      const maxH = Math.max(1, Math.round(box.height * dpr))
      const scale = Math.min(1, maxW / sourceW, maxH / sourceH)
      targetW = Math.max(1, Math.round(sourceW * scale))
      targetH = Math.max(1, Math.round(sourceH * scale))
    }
    if (still.width !== targetW || still.height !== targetH) {
      still.width = targetW
      still.height = targetH
    } else {
      context.clearRect(0, 0, targetW, targetH)
    }
    context.drawImage(source, 0, 0, targetW, targetH)
    return true
  }

  private keep() {
    const { video, still, loaded } = this
    const place = this.place()
    if (!this.ready.get() || !place || isStill(place.clip) || place.clip.path !== loaded || !video || !still || !loaded || !video.videoWidth || video.seeking || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return
    if (!this.drawStill(still, video, video.videoWidth, video.videoHeight)) return
    this.kept.set({ path: loaded, at: video.currentTime })
  }

  /** A still arrived: retain its real pixels for a later clip's handoff too. */
  picture(index: number, sha256: string, image: HTMLImageElement) {
    const place = this.place()
    const still = this.still
    if (!this.holder || !still || place?.index !== index || place.clip.sha256 !== sha256 || !isStill(place.clip) || !image.complete || !image.naturalWidth) return
    if (!this.drawStill(still, image, image.naturalWidth, image.naturalHeight)) return
    this.kept.set({ path: fileOf(place.clip), at: 0 })
    this.ready.set(true)
  }

  /** The frame that's shown, for "Remember this view (B)". Throws on gaps or while a seek is still pending. */
  capture(): { png: Promise<Blob>; frame: number; aspect: number } {
    const place = this.place()
    if (!place || !place.clip.path || place.clip.missing) {
      throw new Error("No frame to remember here.")
    }
    if (this.wanted !== null) {
      throw new Error("Wait for the video frame to appear.")
    }
    const video = this.video
    const liveVideo = Boolean(
      video &&
        this.live.get() &&
        this.ready.get() &&
        this.loaded === place.clip.path &&
        !isStill(place.clip) &&
        video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA &&
        !video.seeking &&
        video.videoWidth > 0 &&
        video.videoHeight > 0,
    )
    const frozen = this.still
    const kept = this.kept.get()
    const hasStill = Boolean(
      frozen &&
        kept?.path === place.clip.path &&
        (isStill(place.clip) || Math.abs(kept.at - timeOf(place, this.frame.get(), this.fps)) <= 1.5 / this.fps) &&
        frozen.width > 0 &&
        frozen.height > 0,
    )
    if (!liveVideo && !hasStill) {
      throw new Error("Wait for the video frame to appear.")
    }
    // Of a saved video Calcifer takes it, at that second and as large as the video: what's played can be a light copy, and a still is only as
    // large as it's shown.
    const { path, sha256 } = place.clip
    if (!isStill(place.clip) && sha256 && !path.startsWith("blob:") && this.projectId) {
      const [width, height, at] = liveVideo && video ? [video.videoWidth, video.videoHeight, video.currentTime] : [frozen!.width, frozen!.height, kept!.at]
      const taken = this.client.transport.fetch(this.client.picture(this.projectId, sha256, at))
      return { png: taken.then((answer) => (answer.ok ? answer.blob() : Promise.reject(new Error("Could not read the video frame.")))), frame: this.frame.get(), aspect: width / height }
    }
    const out = document.createElement("canvas")
    if (liveVideo && video) {
      out.width = video.videoWidth
      out.height = video.videoHeight
      const context = out.getContext("2d")
      if (!context) throw new Error("Could not read the video frame.")
      const picture = typeof VideoFrame === "function" ? new VideoFrame(video) : null
      try {
        context.drawImage(picture ?? video, 0, 0, out.width, out.height)
      } finally {
        picture?.close()
      }
    } else if (frozen) {
      out.width = frozen.width
      out.height = frozen.height
      const context = out.getContext("2d")
      if (!context) throw new Error("Could not read the video frame.")
      context.drawImage(frozen, 0, 0, out.width, out.height)
    }
    const png = new Promise<Blob>((resolve, reject) => {
      out.toBlob((blob) => (blob ? resolve(blob) : reject(new Error("Could not encode the video frame."))), "image/png")
    })
    return { png, frame: this.frame.get(), aspect: out.width / out.height }
  }

  private letGoSoon() {
    clearTimeout(this.letting)
    if (this.video || this.ahead) this.letting = setTimeout(this.stop, LET_GO_MS)
  }

  /** Lets go of its `<video>` and the file's bytes: idle a while, or the box leaving the screen. */
  stop = () => {
    clearTimeout(this.letting)
    if (this.playing.get()) {
      this.playing.set(false)
      this.keep()
    }
    this.turn += 1
    cancelAnimationFrame(this.raf)
    this.gaveUp?.()
    if (this.video) this.discard(this.video, this.playback)
    if (this.ahead) this.discard(this.ahead.video, this.ahead.playback)
    this.video = this.playback = this.ahead = null
    this.loaded = null
    this.wanted = null
    this.live.set(false)
    this.ready.set(false)
  }
}

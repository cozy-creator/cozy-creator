// Playback controller for a single `<video>` element in Focus, driven by the shared transport.
import { type Signal, signal } from "../../ui/signal"
import { bindPlayerAudio } from "./audio"

/** What a transport drives: a cut played clip after clip (Preview), or one video (VideoPlayback). */
export interface Playback {
  readonly frame: Signal<number>
  readonly playing: Signal<boolean>
  toggle(): void
  seek(frame: number): void
}

/** The number of the frame stamped `at` seconds, or null when the stamp can't be right. The player's clock can run a few frames ahead of the
 *  picture. Firefox stamps in seconds, not microseconds, so there every frame would read as 0. */
function frameStamped(at: number, clock: number, rate: number): number | null {
  const frame = Math.round(at * rate)
  return Math.abs(clock - at) < (frame ? 0.5 : 1 / rate) ? frame : null
}

/** One `<video>` as a Playback, its frame read each animation frame while it plays. Before it's open, play or a seek asks it open (`start`),
 *  and the frame wanted is shown once it is. */
export class VideoPlayback implements Playback {
  readonly frame = signal(0)
  readonly playing = signal(false)
  /** How many frames the video it drives holds, once it's read them: what a render has made so far is only known so. */
  readonly length = signal(0)
  /** Its player is full screen (cl-1080): its track goes there with it. */
  readonly full = signal(false)
  /** It has a video's own picture to save, not the still shown before one. */
  readonly pictured = signal(false)
  /** Opens the player when there's nothing to drive yet. */
  start: () => void = () => {}
  private video: HTMLVideoElement | null = null
  private wanted: number | null = null
  private raf = 0
  private off: (() => void) | null = null

  constructor(public fps: number) {}

  /** Drives `video` from now; true when a seek was waiting for it, which it now shows instead of playing. */
  attach(video: HTMLVideoElement | null): boolean {
    this.off?.()
    this.off = null
    this.video = video
    cancelAnimationFrame(this.raf)
    if (!video) {
      this.playing.set(false)
      this.length.set(0)
      this.pictured.set(false)
      return false
    }
    const read = () => this.frame.set(Math.round(video.currentTime * this.fps))
    const measured = () => this.length.set(Number.isFinite(video.duration) ? Math.round(video.duration * this.fps) : 0)
    const pictured = () => this.pictured.set(video.readyState >= 2 && video.videoWidth > 0)
    const tick = () => {
      read()
      this.raf = requestAnimationFrame(tick)
    }
    const played = () => {
      this.playing.set(true)
      cancelAnimationFrame(this.raf)
      this.raf = requestAnimationFrame(tick)
    }
    const stopped = () => {
      this.playing.set(false)
      cancelAnimationFrame(this.raf)
      read()
    }
    const events: Array<[string, () => void]> = [["play", played], ["pause", stopped], ["ended", stopped], ["seeked", read], ["loadedmetadata", read], ["durationchange", measured], ["loadeddata", pictured], ["emptied", pictured]]
    for (const [name, heard] of events) video.addEventListener(name, heard)
    const offAudio = bindPlayerAudio(video)
    this.off = () => {
      offAudio()
      for (const [name, heard] of events) video.removeEventListener(name, heard)
    }
    measured()
    pictured()
    const held = this.wanted
    this.wanted = null
    if (held !== null) {
      video.currentTime = held / this.fps
      return true
    }
    if (!video.paused) played()
    return false
  }

  toggle() {
    const video = this.video
    if (!video) return this.start()
    if (video.paused) void video.play().catch(() => {})
    else video.pause()
  }

  /** Freeze the pixels now. A seek, pause or change of take during PNG encoding
   * must not change which view gets saved. Never include the player controls.
   * `rate` and `frames`: the video's own, as measured. Its frame has a number only when they fill its length: a variable
   * rate can be measured as thousands a second. */
  capture(rate?: number | null, frames?: number | null): { png: Promise<Blob>; frame: number | null; aspect: number } {
    const video = this.video
    if (!video || video.readyState < 2 || video.seeking || !video.videoWidth || !video.videoHeight) {
      throw new Error("Wait for the video frame to appear.")
    }
    const still = document.createElement("canvas")
    still.width = video.videoWidth
    still.height = video.videoHeight
    const context = still.getContext("2d")
    if (!context) throw new Error("Could not read the video frame.")
    // The audio clock can run ahead of the visible picture under load. Read
    // pixels and presentation time from one frame or omit the frame number.
    const picture = typeof VideoFrame === "function" ? new VideoFrame(video) : null
    const steady = rate && frames && Math.abs(video.duration - frames / rate) < 0.1
    const frame = picture && steady ? frameStamped(picture.timestamp / 1_000_000, video.currentTime, rate) : null
    try {
      context.drawImage(picture ?? video, 0, 0, still.width, still.height)
    } finally {
      picture?.close()
    }
    const png = new Promise<Blob>((resolve, reject) => {
      still.toBlob(blob => blob ? resolve(blob) : reject(new Error("Could not encode the video frame.")), "image/png")
    })
    return { png, frame, aspect: still.width / still.height }
  }

  seek(frame: number) {
    const at = Math.max(0, frame)
    this.frame.set(at)
    if (!this.video) {
      this.wanted = at
      return this.start()
    }
    this.video.pause()
    this.video.currentTime = at / this.fps
  }
}

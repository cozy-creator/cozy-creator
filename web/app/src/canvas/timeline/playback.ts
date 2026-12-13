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

/** One `<video>` as a Playback, its frame read each animation frame while it plays. Before it's open, play or a seek asks it open (`start`),
 *  and the frame wanted is shown once it is. */
export class VideoPlayback implements Playback {
  readonly frame = signal(0)
  readonly playing = signal(false)
  /** How many frames the video it drives holds, once it's read them: what a render has made so far is only known so. */
  readonly length = signal(0)
  /** Its player is full screen (cl-1080): its track goes there with it. */
  readonly full = signal(false)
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
      return false
    }
    const read = () => this.frame.set(Math.round(video.currentTime * this.fps))
    const measured = () => this.length.set(Number.isFinite(video.duration) ? Math.round(video.duration * this.fps) : 0)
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
    const events: Array<[string, () => void]> = [["play", played], ["pause", stopped], ["ended", stopped], ["seeked", read], ["loadedmetadata", read], ["durationchange", measured]]
    for (const [name, heard] of events) video.addEventListener(name, heard)
    const offAudio = bindPlayerAudio(video)
    this.off = () => {
      offAudio()
      for (const [name, heard] of events) video.removeEventListener(name, heard)
    }
    measured()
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

import { useLayoutEffect, useRef } from "react"
import type { HeldMedia, Transport } from "../../api/transport"
import { signal } from "../../ui/signal"

/**
 * The first frames of a video's take in Focus and of the takes beside it, as the browser draws them, at their own size: a step to one shows it
 * at once, its player filling in behind (cl-1594). Never a thumbnail (cl-1214), nor another take's (cl-942). The takes beside it are read one
 * at a time, once the one shown is drawn. They're in this page's memory only, and go with the card.
 */
export class FirstFrames {
  readonly changed = signal(0)
  private held = new Map<string, HTMLCanvasElement>()
  private unread = new Set<string>()
  private wanted: string[] = []
  private reading?: { path: string; stop(): void }
  /** The player of the one shown has drawn. */
  private drew = false

  constructor(private transport: Pick<Transport, "media">) {}

  of(path: string) {
    return this.held.get(path)
  }

  /** `path` is shown, `beside` it these, the likeliest first. */
  want(path: string, beside: string[]) {
    if (this.wanted[0] !== path) {
      // The one stepped to loads alone: its player comes first.
      this.reading?.stop()
      this.drew = false
    }
    this.wanted = [path, ...beside]
    for (const held of this.held.keys()) if (!this.wanted.includes(held)) this.held.delete(held)
    if (this.reading && !this.wanted.includes(this.reading.path)) this.reading.stop()
    // A take that landed beside the one shown.
    if (this.drew) this.next()
  }

  /** The player of `path` has drawn. */
  drawn(path: string, video: HTMLVideoElement) {
    if (this.wanted[0] !== path) return
    this.drew = true
    if (!video.currentTime) this.keep(path, video)
    this.next()
  }

  clear() {
    this.wanted = []
    this.reading?.stop()
    this.held.clear()
  }

  private keep(path: string, video: HTMLVideoElement) {
    if (this.held.has(path) || !this.wanted.includes(path)) return
    const canvas = document.createElement("canvas")
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    canvas.getContext("2d")?.drawImage(video, 0, 0)
    this.held.set(path, canvas)
    this.changed.set(this.changed.get() + 1)
  }

  private next() {
    const path = this.reading ? undefined : this.wanted.slice(1).find((path) => !this.held.has(path) && !this.unread.has(path))
    if (!path) return
    const video = document.createElement("video")
    Object.assign(video, { muted: true, playsInline: true, preload: "auto" })
    let media: HeldMedia | undefined
    let done = false
    const stop = () => {
      if (done) return
      done = true
      media?.release()
      this.reading = undefined
    }
    this.reading = { path, stop }
    video.addEventListener("loadeddata", () => {
      if (done) return
      this.keep(path, video)
      stop()
      this.next()
    })
    const failed = () => {
      if (done) return
      this.unread.add(path)
      stop()
      this.next()
    }
    video.addEventListener("error", failed)
    void this.transport.media(path).then((given) => {
      if (done) return given.release()
      media = given
      given.show(video)
    }, failed)
  }
}

export function FirstFrame({ frames, path, beside }: { frames: FirstFrames; path: string; beside: string[] }) {
  const host = useRef<HTMLSpanElement>(null)
  const near = beside.join("\n")
  useLayoutEffect(() => {
    frames.want(path, near ? near.split("\n") : [])
    const show = () => {
      const frame = frames.of(path)
      if (!frame) host.current?.replaceChildren()
      else if (frame.parentElement !== host.current) host.current?.replaceChildren(frame)
    }
    show()
    return frames.changed.subscribe(show)
  }, [frames, path, near])
  return <span ref={host} className="first-frame" />
}

import { type PointerEvent, useCallback, useEffect, useRef, useState } from "react"
import { type HeldPreview, heldPreview } from "../../api/thumbs"
import type { HeldMedia } from "../../api/transport"
import { useConnection } from "../../app/Connection"
import { useAskedImage } from "../../app/media"
import { isControl } from "../../ui/press"
import { tabShown, useSignal } from "../../ui/signal"
import { useCanvasStore } from "../context"

const STRIP_FRAMES = 8
/** How long the pointer rests on a video before its preview plays: one passing over on its way somewhere starts nothing. */
const PREVIEW_AFTER_MS = 250

/** What's been up: coming back on screen is no arrival, and fades nothing. */
const arrived = new Set<string>()

/** What an open box draws of a sound: as wide as Calcifer draws one. */
const FULL = 2048
/** A video's frames each, wherever a strip is drawn at rest: a box's hover, a clip. */
const STRIP_WIDTH = 256

const mediaKey = (project: string | null, key: string) => `${project ?? ""}\0${key}`

/** Clears arrived-thumbnail arrival tracking for a closed/locked project. */
export function clearArrivedMedia(project: string) {
  const prefix = `${project}\0`
  for (const key of arrived) if (key.startsWith(prefix)) arrived.delete(key)
}

/**
 * A thumbnail Calcifer keeps in the project, made as its file landed (cl-982): with no width, what the canvas and every list draw of a
 * picture or a video. Asked for as every file is (`useAskedImage`).
 */
export function Thumb({
  sha256,
  cardWidth,
  strip,
  wave,
  exact,
  className,
  frame,
  pulse,
  onSize,
  onShown,
}: {
  sha256: string
  cardWidth: number
  strip?: number
  /** A video's sound as a waveform, rather than its picture. */
  wave?: boolean
  /** `cardWidth` is the size wanted, not a card's: a small strip stays small. */
  exact?: boolean
  className?: string
  frame?: number
  /** Its frame pulses, faintly, until it's drawn, as a picture's does (cl-982). */
  pulse?: boolean
  onSize?: (aspect: number) => void
  onShown?: () => void
}) {
  const { client } = useConnection()
  const store = useCanvasStore()
  const [loaded, setLoaded] = useState<string>()
  const projectId = store.projectId
  const width = exact ? cardWidth : strip ? STRIP_WIDTH : undefined
  const drawn = mediaKey(projectId, `${sha256}:${width ?? "picture"}`)
  const path = projectId ? client.thumb(projectId, sha256, width, strip, wave) : undefined
  const image = useAskedImage(projectId, sha256, path, () => store.active && store.projectId === projectId)
  // A strip that can't be made leaves the poster under it as it was.
  if (image.failed) return strip || wave ? null : <span className="media-note">No preview</span>
  const waiting = pulse && loaded !== image.src ? <span className="thumb-wait" /> : null
  if (!image.src) return waiting
  return (
    <>
      {waiting}
      <img
        key={image.request}
        src={image.src}
        alt=""
        className={`${className ?? ""} ${arrived.has(drawn) ? "" : "arrives"}`}
        draggable={false}
        style={frame === undefined ? undefined : { transform: `translateX(${(-frame * 100) / (strip ?? 1)}%)` }}
        onError={image.onError}
        onLoad={(event) => {
          const { naturalWidth, naturalHeight } = event.currentTarget
          if (naturalWidth && naturalHeight) onSize?.(naturalWidth / naturalHeight)
          image.onLoad()
          arrived.add(drawn)
          setLoaded(event.currentTarget.src)
          onShown?.()
        }}
      />
    </>
  )
}

/** The picture in a box's frame, one take's alone. At rest, as wide as it's drawn, in line with the rest. Open, its small thumbnail at once, the one
 *  its tile and its box at rest already have, scaled up, and its own resolution over it as soon as that's decoded. Another take's picture is
 *  never what stands in. */
export function FramePicture({
  sha256,
  open,
  restWidth,
  onSize,
  onShown,
}: {
  sha256: string
  open: boolean
  restWidth: number
  onSize: (aspect: number) => void
  onShown: () => void
}) {
  const [full, setFull] = useState(false)
  if (full && !open) setFull(false)
  return (
    <>
      {open && !full && <Thumb sha256={sha256} cardWidth={restWidth} />}
      <Thumb
        sha256={sha256}
        cardWidth={open ? FULL : restWidth}
        exact={open}
        onSize={onSize}
        onShown={() => {
          if (open) setFull(true)
          onShown()
        }}
      />
    </>
  )
}

/** A real unpressed mouse move onto a passive video, carried across its native overlay's mount. */
export interface PreviewHover {
  x: number
  y: number
  at: number
  signal: AbortSignal
}

/**
 * Whether a video's preview plays: once the pointer has rested on it a moment. Only a pointer that moves counts, as a pan slides tiles under
 * one that doesn't; a finger has nothing to rest, and a held button is a drag. A wheel ends it, and so does a press, until the pointer leaves.
 */
export function usePreview(video: boolean, initialHover?: PreviewHover) {
  const [on, setOn] = useState(false)
  const resting = useRef<number | undefined>(undefined)
  const pressed = useRef(false)
  const target = useRef<HTMLElement | null>(null)
  const consumed = useRef<PreviewHover | undefined>(undefined)
  const visible = useSignal(tabShown)
  const hold = useCallback((element: HTMLElement | null) => {
    target.current = element
  }, [])
  const end = useCallback(() => {
    clearTimeout(resting.current)
    resting.current = undefined
    setOn(false)
  }, [])
  useEffect(() => () => clearTimeout(resting.current), [])
  useEffect(() => {
    if (!video || !visible) end()
  }, [video, visible, end])
  useEffect(() => {
    if (!initialHover) {
      if (consumed.current) {
        consumed.current = undefined
        end()
      }
      return
    }
    if (consumed.current === initialHover) return
    consumed.current = initialHover
    if (!video || !visible || initialHover.signal.aborted) return
    const underPointer = () => {
      const element = target.current
      const hit = document.elementFromPoint(initialHover.x, initialHover.y)
      return Boolean(element && hit && element.contains(hit) && !isControl(hit))
    }
    initialHover.signal.addEventListener("abort", end, { once: true })
    if (resting.current === undefined && underPointer()) {
      resting.current = window.setTimeout(() => {
        if (!initialHover.signal.aborted && !pressed.current && underPointer()) setOn(true)
        else resting.current = undefined
      }, Math.max(0, PREVIEW_AFTER_MS - (performance.now() - initialHover.at)))
    }
    return () => {
      initialHover.signal.removeEventListener("abort", end)
      end()
    }
  }, [initialHover, video, visible, end])
  const leave = {
    ref: hold,
    onPointerLeave() {
      pressed.current = false
      end()
    },
  }
  if (!video || !visible) return { on: false, hover: leave }
  return {
    on,
    hover: {
      ...leave,
      onPointerMove(event: PointerEvent<HTMLElement>) {
        if (event.pointerType === "touch" || event.buttons || pressed.current || resting.current !== undefined) return
        resting.current = window.setTimeout(() => setOn(true), PREVIEW_AFTER_MS)
      },
      onPointerDown() {
        pressed.current = true
        end()
      },
      // Seen on the way down: the canvas's pan takes the wheel before it could come back up.
      onWheelCapture: end,
    },
  }
}

/** `path`'s URL for a `<video>` that shows it (`show`, Transport.media): asked of Calcifer in pieces, it holds no connection as it plays,
 *  loops and seeks (cl-1220). Undefined until it's given; the last let go once the next is drawn in its place, its element emptied first
 *  (cl-1314). */
export function useHeldMedia(path: string | undefined): HeldMedia | undefined {
  const { client } = useConnection()
  const [held, setHeld] = useState<{ path: string; media: HeldMedia } | null>(null)
  useEffect(() => {
    if (!path) return
    let live = true
    void client.transport.media(path).then(
      (media) => {
        if (live) setHeld({ path, media })
        else media.release()
      },
      () => {},
    )
    return () => {
      live = false
    }
  }, [client, path])
  useEffect(() => () => held?.media.release(), [held])
  return held && held.path === path ? held.media : undefined
}

/**
 * A video's preview over its poster: a few seconds from the poster's frame on, silent and looping, which Calcifer made once as the file
 * landed. Nothing loads before the hover, it shows from its first frame, and it goes with the hover or with its tile. One asked for before
 * it's made waits for it (`heldPreview`).
 */
export function Preview({ sha256 }: { sha256: string }) {
  const { client } = useConnection()
  const store = useCanvasStore()
  const [playing, setPlaying] = useState(false)
  const [held, setHeld] = useState<HeldMedia>()
  const element = useRef<HTMLVideoElement>(null)
  const asking = useRef<HeldPreview>(undefined)
  const projectId = store.projectId
  useEffect(() => {
    if (!projectId) return
    const preview = (asking.current = heldPreview(
      client.transport,
      projectId,
      sha256,
      client.preview(projectId, sha256),
      setHeld,
    ))
    return () => preview.stop()
  }, [client, projectId, sha256])
  useEffect(() => () => held?.release(), [held])
  const src = held?.url
  // Its bytes and decoder go with it, not when it's collected.
  useEffect(() => {
    const el = element.current
    if (!el || !held) return
    held.show(el)
    el.play().catch(() => {})
    return () => {
      el.removeAttribute("src")
      el.load()
    }
  }, [held])
  if (!src) return null
  return (
    <video
      ref={element}
      className={`preview ${playing ? "on" : ""}`}
      aria-hidden
      muted
      loop
      playsInline
      disablePictureInPicture
      onPlaying={() => setPlaying(true)}
      onError={(event) => {
        if (event.currentTarget.error?.code === MediaError.MEDIA_ERR_NETWORK) return
        setHeld(undefined)
        asking.current?.failed()
      }}
    />
  )
}

/** A video's frames walked across, one picture from Calcifer, so no `<video>` opens until it's clicked. */
export function WalkedFrames({ sha256, cardWidth, at }: { sha256: string; cardWidth: number; at: number }) {
  return (
    <Thumb
      sha256={sha256}
      cardWidth={cardWidth}
      strip={STRIP_FRAMES}
      frame={Math.min(STRIP_FRAMES - 1, Math.floor(at * STRIP_FRAMES))}
      className="strip"
    />
  )
}

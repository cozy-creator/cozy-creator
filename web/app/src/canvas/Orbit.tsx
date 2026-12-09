import { type KeyboardEvent, type PointerEvent, type ReactNode, useEffect, useRef, useState } from "react"
import { createPortal } from "react-dom"
import type { Playback } from "../api/transport"
import { useConnection } from "../app/Connection"
import { useFocusLayer } from "./FocusFrame"
import { useFullScreen } from "./FullScreen"
import type { Shown } from "./shown"
import { FullScreenButton } from "./timeline/Player"

/** What a file's `orbit` metadata says (design/file-metadata.md): how far one pass turns, which way, and whether its last frame meets its first. */
export interface Orbit {
  degrees: number
  direction: "cw" | "ccw"
  loops: boolean
}

/** What turning orbit viewing on gives any video: one whole turn, clockwise, looping. */
const ORBIT: Orbit = { degrees: 360, direction: "cw", loops: true }

/** A video's `orbit`, read as found: what's missing or malformed takes the whole turn's. None: it plays. */
export function orbitOf(shown: { metadata?: Record<string, unknown> } | null | undefined): Orbit | null {
  const said = shown?.metadata?.orbit
  if (!said || typeof said !== "object") return null
  const held = said as Record<string, unknown>
  const degrees = typeof held.degrees === "number" && held.degrees > 0 ? held.degrees : ORBIT.degrees
  return { degrees, direction: held.direction === "ccw" ? "ccw" : "cw", loops: held.loops !== false }
}

/** The frame an angle shows: `floor(angle / degrees × frames) mod frames`, held at its ends when it doesn't loop. */
export function frameAt(angle: number, orbit: Orbit, frames: number): number {
  const at = Math.floor((angle / orbit.degrees) * frames)
  return orbit.loops ? ((at % frames) + frames) % frames : Math.min(frames - 1, Math.max(0, at))
}

/** A drag one stage wide turns a whole circle, as the demo the owner approved does; an arrow key 5°. */
const PER_WIDTH = 360
const STEP = 5
const R = 38

/** The angle as it's shown: within one pass when it loops, held at its ends when it doesn't. */
const within = (angle: number, orbit: Orbit) => (orbit.loops ? ((angle % orbit.degrees) + orbit.degrees) % orbit.degrees : Math.max(0, Math.min(orbit.degrees, angle)))

/** Where on the dial an angle is: 0° at the top, clockwise. */
const onDial = (angle: number, radius = R) => {
  const rad = ((angle - 90) * Math.PI) / 180
  return { x: 50 + radius * Math.cos(rad), y: 50 + radius * Math.sin(rad) }
}

function Dial({ angle }: { angle: number }) {
  const dot = onDial(angle)
  const full = angle >= 359.5
  const arc = !full && angle >= 0.5 ? `M 50 12 A ${R} ${R} 0 ${angle % 360 > 180 ? 1 : 0} 1 ${dot.x} ${dot.y}` : ""
  const ticks = Array.from({ length: 24 }, (_, i) => i * 15)
  return (
    <svg className="orbit-dial" viewBox="0 0 100 100" aria-hidden="true">
      <circle cx={50} cy={50} r={R} className="ring" />
      {ticks.map((tick) => {
        const from = onDial(tick, tick % 90 ? 34 : 31)
        const to = onDial(tick)
        return <line key={tick} x1={from.x} y1={from.y} x2={to.x} y2={to.y} className={tick % 90 ? "tick" : "tick major"} />
      })}
      {full ? <circle cx={50} cy={50} r={R} className="arc" /> : arc && <path d={arc} className="arc" />}
      <circle cx={dot.x} cy={dot.y} r={4.5} className="dot" />
    </svg>
  )
}

/** Fallback timeout in case a browser drops a `seeked` event on an orbit scrub. */
const SEEK_FALLBACK_MS = 500

export function OrbitView({ path, shown, orbit, name }: { path: string; shown: Shown; orbit: Orbit; name?: string }) {
  const { client } = useConnection()
  const video = useRef<HTMLVideoElement>(null)
  const [angle, setAngle] = useState(0)
  const [ready, setReady] = useState(false)
  const [spinning, setSpinning] = useState(false)
  const [used, setUsed] = useState(false)
  const [failed, setFailed] = useState(false)
  const [copied, setCopied] = useState(false)
  // Its own length, read from the element: a take just landed isn't measured yet, and one frame would turn nothing (cl-1131).
  const [length, setLength] = useState(0)
  const screen = useFullScreen(true)
  const layer = useFocusLayer()
  const at = useRef(0)
  const seek = useRef<{ pending: number | null; busy: boolean; timer?: ReturnType<typeof setTimeout> }>({ pending: null, busy: false })
  const copyTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  const drag = useRef<{ x: number; from: number; last: number; t: number; v: number } | null>(null)
  const frameId = useRef(0)
  const fps = shown.fps ?? 24
  const frames = Math.max(1, shown.frames ?? (Math.round(((shown.duration_ms ?? 0) / 1000 || length) * fps) || 1))
  const sign = orbit.direction === "ccw" ? -1 : 1
  const shownAngle = within(angle, orbit)
  const shownDeg = orbit.loops ? Math.round(shownAngle) % 360 : Math.round(shownAngle)
  const frame = frameAt(shownAngle, orbit, frames)

  useEffect(() => () => clearTimeout(copyTimer.current), [])

  // Its file while it's open, asked of Calcifer in pieces: every frame a seek away, holding no connection (cl-1220).
  useEffect(() => {
    const el = video.current
    if (!el) return
    let live = true
    let playback: Playback | null = null
    clearTimeout(seek.current.timer)
    seek.current = { pending: null, busy: false }
    setReady(false)
    setSpinning(false)
    setLength(0)
    setFailed(false)
    client.transport.play(path, el).then((opened) => {
      if (!live) return opened.stop()
      playback = opened
    }, () => {
      if (live) setFailed(true)
    })
    return () => {
      live = false
      clearTimeout(seek.current.timer)
      seek.current = { pending: null, busy: false }
      cancelAnimationFrame(frameId.current)
      playback?.stop()
    }
  }, [client, path])

  const flush = () => {
    const el = video.current
    const held = seek.current
    if (!el || held.pending === null || !el.duration) return
    const target = Math.min(held.pending, Math.max(0, el.duration - 0.001))
    held.pending = null
    if (Math.abs(el.currentTime - target) < 1e-4) return
    held.busy = true
    clearTimeout(held.timer)
    held.timer = setTimeout(() => {
      if (!seek.current.busy) return
      seek.current.busy = false
      flush()
    }, SEEK_FALLBACK_MS)
    el.currentTime = target
  }
  const turn = (to: number) => {
    const next = orbit.loops ? to : Math.max(0, Math.min(orbit.degrees, to))
    at.current = next
    setAngle(next)
    seek.current.pending = (frameAt(within(next, orbit), orbit, frames) + 0.5) / fps
    if (!seek.current.busy) flush()
  }
  const stopSpin = () => {
    const el = video.current
    if (el && spinning) {
      el.pause()
      el.loop = false
    }
    setSpinning(false)
  }
  const spin = () => {
    const el = video.current
    if (!el) return
    if (spinning) return stopSpin()
    setUsed(true)
    setSpinning(true)
    el.loop = orbit.loops
    el.play().catch(() => setSpinning(false))
    const track = () => {
      if (el.paused) return setSpinning(false)
      const now = el.duration ? (el.currentTime / el.duration) * orbit.degrees : 0
      at.current = now
      setAngle(now)
      frameId.current = requestAnimationFrame(track)
    }
    frameId.current = requestAnimationFrame(track)
  }

  const down = (event: PointerEvent<HTMLDivElement>) => {
    // A Shift or middle-button drag pans the frame it's zoomed in; a right press is its box's menu.
    if (event.button !== 0 || event.shiftKey || (event.target as HTMLElement).closest("button")) return
    stopSpin()
    cancelAnimationFrame(frameId.current)
    setUsed(true)
    drag.current = { x: event.clientX, from: at.current, last: event.clientX, t: performance.now(), v: 0 }
    event.currentTarget.setPointerCapture(event.pointerId)
  }
  const move = (event: PointerEvent<HTMLDivElement>) => {
    const held = drag.current
    if (!held) return
    // As fitted: a drag across the frame turns it a whole circle, however far Focus has zoomed it.
    const width = event.currentTarget.getBoundingClientRect().width / (layer?.scale() ?? 1) || 1
    const now = performance.now()
    turn(held.from + ((sign * (event.clientX - held.x)) / width) * PER_WIDTH)
    held.v = (((sign * (event.clientX - held.last)) / width) * PER_WIDTH) / Math.max(1, now - held.t)
    held.last = event.clientX
    held.t = now
  }
  // Let go moving, it coasts to a stop, unless motion is to be kept down.
  const up = () => {
    const held = drag.current
    drag.current = null
    if (!held || matchMedia("(prefers-reduced-motion: reduce)").matches) return
    let v = held.v
    const glide = () => {
      if (Math.abs(v) < 0.004) return
      turn(at.current + v * 16)
      v *= 0.92
      frameId.current = requestAnimationFrame(glide)
    }
    frameId.current = requestAnimationFrame(glide)
  }
  const key = (event: KeyboardEvent<HTMLDivElement>) => {
    const by = event.key === "ArrowRight" ? STEP : event.key === "ArrowLeft" ? -STEP : 0
    if (!by) return
    event.preventDefault()
    stopSpin()
    setUsed(true)
    turn(at.current + sign * by)
  }

  // In Focus, over the frame and never zoomed with it.
  const onTop = (node: ReactNode) => (layer?.overlay ? createPortal(node, layer.overlay) : node)
  return (
    <div
      className={`orbit canvas-control ${ready ? "ready" : ""}`}
      data-looked-at=""
      role="slider"
      tabIndex={0}
      aria-label="Turn"
      aria-valuemin={0}
      aria-valuemax={orbit.degrees}
      aria-valuenow={Math.round(shownAngle)}
      aria-valuetext={`${Math.round(shownAngle)}°, frame ${frame + 1} of ${frames}`}
      data-angle={shownAngle.toFixed(2)}
      data-frame={frame}
      data-frames={frames}
      onPointerDown={down}
      onPointerMove={move}
      onPointerUp={up}
      onPointerCancel={up}
      onKeyDown={key}
    >
      <video
        ref={video}
        className="orbit-video"
        muted
        playsInline
        preload="auto"
        onLoadedMetadata={(event) => setLength(Number.isFinite(event.currentTarget.duration) ? event.currentTarget.duration : 0)}
        onLoadedData={() => {
          setReady(true)
          turn(at.current)
        }}
        onSeeked={() => {
          clearTimeout(seek.current.timer)
          seek.current.busy = false
          flush()
        }}
        onEnded={() => setSpinning(false)}
        onError={() => {
          clearTimeout(seek.current.timer)
          seek.current.busy = false
          setSpinning(false)
          setFailed(true)
        }}
      />
      {failed && <span className="media-note over">This orbit can't be played</span>}
      {!used && !failed && onTop(<span className="orbit-hint">Drag to turn</span>)}
      {onTop(<div className="orbit-bar canvas-control">
        <Dial angle={shownAngle} />
        <span className="orbit-deg">{shownDeg}°</span>
        <button
          type="button"
          className="orbit-act canvas-control"
          title={name ? `Copy <${name}:${shownDeg}deg>` : `Copy ${shownDeg}deg`}
          onClick={() => {
            const mention = name ? `<${name}:${shownDeg}deg>` : `${shownDeg}deg`
            void navigator.clipboard?.writeText(mention).then(() => {
              setCopied(true)
              clearTimeout(copyTimer.current)
              copyTimer.current = setTimeout(() => setCopied(false), 1500)
            }, () => {})
          }}
        >
          {copied ? "Copied" : "Copy angle"}
        </button>
        <button type="button" className="orbit-act canvas-control" aria-pressed={spinning} onClick={spin}>
          {spinning ? "Stop" : "Spin"}
        </button>
        <button
          type="button"
          className="orbit-act canvas-control"
          onClick={() => {
            stopSpin()
            turn(0)
          }}
        >
          Front
        </button>
        {screen && <FullScreenButton full={screen.full} toggle={screen.toggle} className="orbit-act orbit-full canvas-control" />}
      </div>)}
    </div>
  )
}

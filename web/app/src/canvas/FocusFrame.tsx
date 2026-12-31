import { createContext, type PointerEvent, type ReactNode, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react"
import { createPortal } from "react-dom"
import { isControl, isTextInput } from "../ui/press"
import { useSignal } from "../ui/signal"
import { useCanvasStore } from "./context"
import { useChatBeside, useGoesThere, useHasRoom } from "./FocusColumn"
import { clampSizeToRoom, type FocusResizeStage } from "./focusResizeMath"
import { canFull, enterFull, fullElement, fullNow, FullScreenContext, justLeft, leaveFull } from "./FullScreen"

type Camera = { scale: number; x: number; y: number }
export type { FocusResizeStage }
export interface FocusResize {
  start(): FocusResizeStage | null
  move(displayWidth: number, displayHeight: number): void
  end(settle?: boolean): void
}
const ResizeContext = createContext<FocusResize | null>(null)
export const useFocusResize = () => useContext(ResizeContext)
/** Stage transform applied uniformly to Box 1 while Dual-Box outpaint framing is active. */
export interface CropStageTransform {
  scale: number
  tx: number
  ty: number
  dragging?: boolean
}
/** What's drawn over the frame and never zoomed with it (an orbit's bar, a picture's Edit, or Focus crop), and how far it's zoomed now. */
export interface FocusLayer {
  overlay: HTMLElement | null
  cropBar: HTMLElement | null
  /** It has a panel below it. */
  hangs: boolean
  /** Its first line, the video's time: its player's bar, or which part of it is changed. */
  part: HTMLElement | null
  setPart(line: HTMLElement | null): void
  /** Below it stands a call that can be opened. */
  setCalls(calls: boolean): void
  /** How often somebody has left the words on its sheet. */
  left: number
  leave(): void
  scale(): number
  setCropStage(stage: CropStageTransform | null): void
}
const LayerContext = createContext<FocusLayer | null>(null)
export const useFocusLayer = () => useContext(LayerContext)

/** Image-space pan/zoom never changes the Wander camera. */
/** What sits right under the frame (a video's segments and Redo): its row's height is kept out of the fit. */
const UNDER = 44
/** Between the frame and what's below it. */
const GAP = 16
/** What's below the frame has at most this much of the room: its last part scrolls past it, never what its menus open from. */
const BELOW_MOST = 0.5
/** Narrower than this its rows don't fit: a tall picture's settings are wider than it. */
const BELOW_LEAST = 560
/** Opened, the panel leaves this much of the room to a picture, and to a sheet its words and what stands below them, half of the room at most. */
const ABOVE = 0.42
const ABOVE_LEAST = 190
const PILLS = 92
/** How high the panel is shut, until it has been seen so. */
const SHUT = 162
const belowWidth = (frame: number, room: number) => Math.min(room, Math.max(BELOW_LEAST, frame))
/** Room kept around the frame while cropping: horizontal handle clearance and bottom floating toolbar clearance. */
const CROP_SIDE_PAD = 28
const CROP_VERTICAL_PAD = 84
/** Full screen, the transport goes once the pointer has rested this long, and comes back as it moves (cl-1080). */
const REST_MS = 2500
/** Brief glide onto the committed snapped aspect ratio after a corner drag ends (never active during drag or window resize). */
const SETTLE_MS = 140
/** The most a picture or a video zooms: 8× its fit, or to 8 screen pixels to each of its own where that's more, so one of any size can be
 *  looked at pixel by pixel (cl-1184). */
const MOST = 8

/** One viewer for a picture, a video and an orbit (cl-1190; Paul, 11-17: "on videos, especially the 360 orbits, I should be able to zoom
 *  in on a section of the video"), as image viewers do it: the wheel or a pinch zooms about the pointer; zoomed, a drag pans, or, on an
 *  orbit, whose drag turns it, a Shift-drag or a middle-button drag (as 3D viewers pan); a double-click or Fit goes back to the fit, and
 *  at the fit a player's double-click is full screen. A video plays and scrubs on as it's zoomed. Zoomed in past one screen pixel to each
 *  of its own, its pixels are drawn as they are (`pixels`: its own size).
 *  `zooms` false: a player that's its own control (an Edit's cut, cl-957) is only fitted. `wheelZoom` `"modifier"` requires Ctrl/Meta
 *  (pinch or Ctrl/Cmd+wheel) to zoom so plain wheel scrolling passes through to an enclosing scroll container. `full`: it plays, and goes
 *  full screen (cl-1080), letterboxed on black at its own aspect, what's `under` it over its bottom.
 *  `underIn`: where that is instead while it isn't full screen, a Timeline's bar. With a panel `below`, that's its first line.
 *  `below`: a panel under the frame and as wide as it (cl-1927). Opened (`callOpen`) it takes what the frame leaves: a picture gets smaller as a whole,
 *  a `sheet` is as high as its words. The frame then hangs from the top, has the height the panel leaves, and what's
 *  zoomed in it is seen through it alone.
 *  `side`: what stands beside it but the chat and the takes, a Timeline's assets, as it opens and folds. */
export function FocusFrame({ aspect, pixels, active = true, fitted = true, zooms = true, wheelZoom = "always", full: plays = !zooms, cropping = false, under: given, underIn, below, side, sheet = false, children }: { aspect: number; active?: boolean; pixels?: { width: number; height: number }; fitted?: boolean; zooms?: boolean; wheelZoom?: "always" | "modifier"; full?: boolean; cropping?: boolean; under?: ReactNode; underIn?: HTMLElement | null; below?: ReactNode; side?: unknown; /** It holds words being written. */ sheet?: boolean; children: ReactNode }) {
  const zoomable = fitted && zooms && !cropping
  const store = useCanvasStore()
  const element = useRef<HTMLDivElement>(null)
  const stack = useRef<HTMLDivElement>(null)
  // What opens beside it takes its place at once, and this gives way; what's folded leaves its room to this.
  const chat = useChatBeside()
  const takes = useHasRoom(!useSignal(store.takesShut))
  const sides = `${chat} ${takes} ${side}`
  useGoesThere(stack, sides)
  const [room, setRoom] = useState({ width: 0, height: 0 })
  const [camera, setCamera] = useState<Camera>({ scale: 1, x: 0, y: 0 })
  const [resizing, setResizing] = useState(false)
  const [settling, setSettling] = useState(false)
  const [resizeRev, setResizeRev] = useState(0)
  const resizingRef = useRef(false)
  const unmountedRef = useRef(false)
  const liveSize = useRef<{ width: number; height: number } | null>(null)
  const settleTimer = useRef<number | null>(null)
  const cameraNow = useRef(camera)
  cameraNow.current = camera
  const dragging = useRef<{ id: number; x: number; y: number; from: Camera } | null>(null)
  const moved = useRef(false)
  const frame = useRef<HTMLDivElement>(null)
  const underEl = useRef<HTMLDivElement>(null)
  const belowEl = useRef<HTMLDivElement>(null)
  const [belowHeight, setBelowHeight] = useState(0)
  const [part, setPart] = useState<HTMLElement | null>(null)
  const [left, setLeft] = useState(0)
  const [calls, setCalls] = useState(false)
  const [overlay, setOverlay] = useState<HTMLDivElement | null>(null)
  const [cropBar, setCropBar] = useState<HTMLDivElement | null>(null)
  const [cropBarHeight, setCropBarHeight] = useState(0)
  const [cropStage, setCropStage] = useState<CropStageTransform | null>(null)
  const player = plays && canFull()
  const showing = useSignal(fullElement)
  const full = showing !== null && showing === element.current
  const hangs = below != null
  // In the panel below, where there's one: over the picture only full screen.
  const into = underIn === undefined && hangs ? part : underIn
  const under = full || into === undefined ? given : undefined
  const [offered, setOffered] = useState(false)
  const offers = useRef(0)
  const offer = useCallback(() => {
    if (++offers.current === 1) setOffered(true)
    return () => {
      if (--offers.current === 0) setOffered(false)
    }
  }, [])
  const toggle = useCallback(() => {
    const held = element.current
    if (!held) return
    if (fullNow() === held) leaveFull()
    else enterFull(held)
  }, [])
  const screen = useMemo(() => ({ full, toggle, offer }), [full, toggle, offer])
  const [resting, setResting] = useState(false)
  // Full screen, what's under it lies over the picture, which has the whole height.
  const cropVerticalPad = Math.max(
    room.width > 0 && room.width < 960 ? 124 : CROP_VERTICAL_PAD,
    cropBarHeight > 0 ? cropBarHeight + 28 : 0,
  )
  const open = useSignal(store.callOpen) && calls && hangs && !full && !cropping
  const [words, setWords] = useState(0)
  const above = Math.round(sheet ? Math.max(ABOVE_LEAST, Math.min(room.height / 2, words + PILLS)) : room.height * ABOVE)
  const roomWidth = cropping ? Math.max(0, room.width - CROP_SIDE_PAD) : room.width
  const belowRoom = open ? room.height - above : belowHeight && !full ? belowHeight + GAP : 0
  const roomHeight = Math.max(0, room.height - belowRoom - (under && !full ? UNDER : 0) - (cropping && !full ? cropVerticalPad : 0))
  const loose = open && sheet
  // As wide as with the panel shut: opened, only what's below it grows.
  const shut = roomWidth && room.height ? Math.min(roomWidth, Math.max(0, room.height - (belowHeight || SHUT) - GAP) * aspect) : 0
  const fitWidth = loose ? shut : fitted && roomWidth && roomHeight ? Math.min(roomWidth, roomHeight * aspect) : roomWidth
  const fitHeight = fitted && fitWidth && !loose ? fitWidth / aspect : roomHeight
  const activeSize = resizing ? liveSize.current : null
  const width = activeSize?.width ?? fitWidth
  const height = activeSize?.height ?? fitHeight
  const shown = resizing || cropping ? { scale: 1, x: 0, y: 0 } : camera
  // Its own width as it's drawn: a file whose measured sides lie the other way from its shape (turned by its EXIF) is drawn turned.
  const own = pixels ? ((pixels.width >= pixels.height) === (aspect >= 1) ? pixels.width : pixels.height) : 0
  const density = (window.devicePixelRatio || 1) * (window.visualViewport?.scale ?? 1)
  const most = Math.max(MOST, own && width ? (MOST * own) / (width * density) : 0)
  // Screen pixels to each of its own now. Zoomed in past one each, they're drawn as they are; fitted, smoothed, however small its file.
  const across = own && width ? (width * shown.scale * density) / own : 0
  const pixelated = shown.scale > 1 && across > 1.001
  const now = { width, height, room, seen: hangs ? { width, height } : room, roomHeight, most, hasUnder: Boolean(under), full }
  const geometry = useRef(now)
  geometry.current = now
  const bound = useCallback((next: Camera): Camera => {
    const g = geometry.current
    const x = Math.max(0, (g.width * next.scale - g.seen.width) / 2)
    const y = Math.max(0, (g.height * next.scale - g.seen.height) / 2)
    return { scale: next.scale, x: Math.max(-x, Math.min(x, next.x)), y: Math.max(-y, Math.min(y, next.y)) }
  }, [])
  const zoom = useCallback((value: number, relative = false, point = { x: 0, y: 0 }) => {
    if (resizingRef.current) return
    setCamera((was) => {
      const scale = Math.max(1, Math.min(geometry.current.most, relative ? was.scale * value : value))
      return bound({ scale, x: point.x - (point.x - was.x) * scale / was.scale, y: point.y - (point.y - was.y) * scale / was.scale })
    })
  }, [bound])
  const reset = useCallback(() => setCamera({ scale: 1, x: 0, y: 0 }), [])
  useEffect(() => {
    const said = loose ? frame.current?.querySelector<HTMLElement>(".in-frame .mention-text") : null
    if (!said) return
    const measure = () => setWords(said.scrollHeight)
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(said)
    // What's typed changes its height only where it isn't held: then it scrolls.
    said.addEventListener("input", measure)
    return () => {
      observer.disconnect()
      said.removeEventListener("input", measure)
    }
  }, [loose, children])
  const layer = useMemo<FocusLayer>(() => ({ overlay, cropBar, hangs, part, setPart, setCalls, left, leave: () => setLeft((n) => n + 1), scale: () => cameraNow.current.scale, setCropStage }), [overlay, cropBar, hangs, part, left])
  const startResize = useCallback((): FocusResizeStage | null => {
    if (unmountedRef.current) return null
    const viewerEl = element.current
    const frameEl = frame.current
    if (!viewerEl || !frameEl) return null
    if (settleTimer.current !== null) {
      window.clearTimeout(settleTimer.current)
      settleTimer.current = null
    }
    setSettling(false)
    const viewerRect = viewerEl.getBoundingClientRect()
    const frameRect = frameEl.getBoundingClientRect()
    const reserveUnder = geometry.current.hasUnder && !geometry.current.full
    const maxWidth = viewerEl.clientWidth || viewerRect.width
    const maxHeight = hangs ? geometry.current.roomHeight : Math.max(0, (viewerEl.clientHeight || viewerRect.height) - (reserveUnder ? UNDER : 0))
    const underHeight = reserveUnder ? (underEl.current?.getBoundingClientRect().height || UNDER) : 0
    const centerX = viewerRect.left + viewerRect.width / 2
    const centerY = viewerRect.top + (viewerRect.height - underHeight) / 2
    const wasZoomed = cameraNow.current.scale > 1 || cameraNow.current.x !== 0 || cameraNow.current.y !== 0
    liveSize.current = { width: frameRect.width, height: frameRect.height }
    resizingRef.current = true
    cameraNow.current = { scale: 1, x: 0, y: 0 }
    reset()
    setResizing(true)
    return {
      centerX,
      centerY,
      top: hangs ? viewerRect.top : undefined,
      maxWidth,
      maxHeight,
      wasZoomed,
      frameRect: {
        left: frameRect.left,
        top: frameRect.top,
        right: frameRect.right,
        bottom: frameRect.bottom,
        width: frameRect.width,
        height: frameRect.height,
      },
    }
  }, [reset, hangs])
  const moveResize = useCallback((displayWidth: number, displayHeight: number) => {
    if (!resizingRef.current || unmountedRef.current) return
    const g = geometry.current
    const reserveUnder = g.hasUnder && !g.full
    const maxWidth = g.room.width || element.current?.clientWidth || 0
    const maxHeight = g.roomHeight || Math.max(0, (element.current?.clientHeight || 0) - (reserveUnder ? UNDER : 0))
    if (maxWidth <= 0 || maxHeight <= 0) return
    const clamped = clampSizeToRoom(displayWidth, displayHeight, maxWidth, maxHeight)
    if (clamped.width <= 0 || clamped.height <= 0) return
    liveSize.current = clamped
    if (frame.current) {
      frame.current.style.width = `${clamped.width}px`
      frame.current.style.height = `${clamped.height}px`
    }
    if (underEl.current && !g.full) {
      underEl.current.style.width = `${clamped.width}px`
    }
    if (belowEl.current) belowEl.current.style.width = `${belowWidth(clamped.width, maxWidth)}px`
  }, [])
  const endResize = useCallback((settle = true) => {
    if (!resizingRef.current) return
    resizingRef.current = false
    liveSize.current = null
    if (unmountedRef.current) return
    setResizing(false)
    setResizeRev((n) => n + 1)
    reset()
    if (settleTimer.current !== null) {
      window.clearTimeout(settleTimer.current)
      settleTimer.current = null
    }
    if (!settle) {
      setSettling(false)
      return
    }
    setSettling(true)
    settleTimer.current = window.setTimeout(() => {
      settleTimer.current = null
      if (!unmountedRef.current) setSettling(false)
    }, SETTLE_MS)
  }, [reset])
  const resizeApi = useMemo<FocusResize>(() => ({ start: startResize, move: moveResize, end: endResize }), [startResize, moveResize, endResize])
  useEffect(() => {
    unmountedRef.current = false
    return () => {
      unmountedRef.current = true
      resizingRef.current = false
      liveSize.current = null
      if (settleTimer.current !== null) {
        window.clearTimeout(settleTimer.current)
        settleTimer.current = null
      }
    }
  }, [])
  useLayoutEffect(() => {
    if (resizingRef.current) return
    if (frame.current) {
      frame.current.style.width = width ? `${width}px` : "100%"
      frame.current.style.height = height ? `${height}px` : "100%"
    }
    if (underEl.current && !full) {
      underEl.current.style.width = width ? `${width}px` : "100%"
    }
  }, [resizing, resizeRev, width, height, full])
  useLayoutEffect(() => {
    if (!element.current) return
    const held = element.current
    const measure = () => setRoom((was) => was.width === held.clientWidth && was.height === held.clientHeight ? was : { width: held.clientWidth, height: held.clientHeight })
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(held)
    return () => observer.disconnect()
  }, [sides])
  useLayoutEffect(() => {
    const held = belowEl.current
    if (!hangs || !held) return setBelowHeight(0)
    const measure = () => {
      // Opened, it's as high as there's room, and is to be as high as before once it's shut.
      if (!held.querySelector(".full-call[data-open]")) setBelowHeight(held.firstElementChild?.scrollHeight ?? 0)
    }
    measure()
    const observer = new ResizeObserver(measure)
    // What it holds comes and goes, and only its whole height says how much room it wants.
    const parts = held.firstElementChild
    const watch = () => {
      observer.disconnect()
      for (const part of [held, ...(parts ? [parts, ...parts.children] : [])]) observer.observe(part)
    }
    watch()
    const changes = new MutationObserver(watch)
    if (parts) changes.observe(parts, { childList: true })
    return () => {
      observer.disconnect()
      changes.disconnect()
    }
  }, [hangs, full])
  useLayoutEffect(() => {
    if (cropping) reset()
    else {
      setCropStage(null)
      setCropBarHeight(0)
    }
  }, [cropping, reset])
  useLayoutEffect(() => {
    if (!cropping || !cropBar) {
      setCropBarHeight(0)
      return
    }
    const measureBar = () => {
      const h = Math.ceil(cropBar.getBoundingClientRect().height)
      setCropBarHeight((was) => (was === h ? was : h))
    }
    measureBar()
    const observer = new ResizeObserver(measureBar)
    observer.observe(cropBar)
    return () => observer.disconnect()
  }, [cropping, cropBar])
  useLayoutEffect(() => {
    if (!resizingRef.current) setCamera((was) => { const next = bound(was); return was.x === next.x && was.y === next.y && was.scale === next.scale ? was : next })
  }, [width, height, room.width, room.height, bound])
  useLayoutEffect(() => {
    // Multiple viewers have independent cameras. Only the active one owns keyboard zoom.
    if (!active) return
    const by = (direction: number) => { if (zoomable) zoom(direction > 0 ? 1.25 : 0.8, true) }
    const to = (scale: number) => { if (zoomable) zoom(scale) }
    return store.bindPorts({ focusZoomBy: by, focusZoomTo: to, focusFit: reset })
  }, [active, zoomable, store, zoom, reset])
  useLayoutEffect(() => {
    if (!zoomable || !element.current) return
    const held = element.current
    const wheel = (event: WheelEvent) => {
      // Its own controls: the wheel there is theirs, not the frame's. A video and an orbit are what's looked at, so they zoom.
      if (isControl(event.target)) return
      if (wheelZoom === "modifier" && !event.ctrlKey && !event.metaKey) return
      event.preventDefault()
      event.stopPropagation()
      // About the pointer: from the middle of the frame as fitted, which a video's transport under it moves off the viewer's.
      const r = (frame.current ?? held).getBoundingClientRect()
      // A pinch comes as the wheel with Ctrl, in small steps: each counts five times a wheel's.
      zoom(Math.exp(-event.deltaY * (event.deltaMode === 1 ? 0.032 : event.ctrlKey ? 0.01 : 0.002)), true, { x: event.clientX - r.left - r.width / 2, y: event.clientY - r.top - r.height / 2 })
    }
    held.addEventListener("wheel", wheel, { passive: false })
    return () => held.removeEventListener("wheel", wheel)
  }, [zoomable, wheelZoom, zoom])
  // F toggles full screen, but in a field of words; Esc leaves it, and only it (cl-1080).
  const offering = player && offered
  useEffect(() => {
    if (!offering) return
    const key = (event: KeyboardEvent) => {
      const held = element.current
      if (!held || event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey) return
      if (event.key === "Escape") {
        if (fullNow() !== held && !justLeft()) return
        event.preventDefault()
        leaveFull()
      } else if (event.key.toLowerCase() === "f" && !event.repeat && !isTextInput(event.target, { includeSelect: true })) {
        event.preventDefault()
        toggle()
      }
    }
    document.addEventListener("keydown", key)
    return () => document.removeEventListener("keydown", key)
  }, [offering, toggle])
  // Full screen, its transport goes once the pointer rests, and comes back as it moves: over the transport, it stays.
  useEffect(() => {
    const held = element.current
    if (!full || !held) return
    let timer = 0
    const wake = (event?: Event) => {
      setResting(false)
      clearTimeout(timer)
      if (!(event?.target instanceof Element && event.target.closest(".focus-under"))) timer = window.setTimeout(() => setResting(true), REST_MS)
    }
    wake()
    held.addEventListener("pointermove", wake)
    held.addEventListener("pointerdown", wake)
    return () => {
      clearTimeout(timer)
      held.removeEventListener("pointermove", wake)
      held.removeEventListener("pointerdown", wake)
      setResting(false)
    }
  }, [full])
  const end = (event: PointerEvent<HTMLDivElement>) => {
    if (dragging.current?.id !== event.pointerId) return
    dragging.current = null
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId)
  }
  /** Whether a press here pans: zoomed, on what's looked at, by a plain drag, or, where a plain drag is the orbit's turn, Shift or the
   *  middle button. */
  const pans = (event: { button: number; shiftKey: boolean; target: EventTarget }) => {
    const target = event.target as Element
    if (resizingRef.current || !zoomable || cameraNow.current.scale <= 1 || isControl(target) || !target.closest(".focus-image-transform")) return false
    return event.button === 1 || (event.button === 0 && (event.shiftKey || !target.closest(".orbit")))
  }
  return <ResizeContext.Provider value={resizeApi}><LayerContext.Provider value={layer}><FullScreenContext.Provider value={player ? screen : null}><div ref={element} className="focus-viewer" data-hangs={hangs || undefined} data-zoomed={shown.scale > 1 || undefined} data-resizing={resizing || undefined} data-settling={(!resizing && settling) || undefined} data-cropping={cropping || undefined} data-full={full || undefined} data-resting={(full && resting) || undefined} onDoubleClick={(event) => {
    if (isControl(event.target)) return
    // Zoomed, a double-click goes back to the fit; at the fit, a player's toggles full screen.
    if (zoomable && cameraNow.current.scale > 1) {
      event.stopPropagation()
      reset()
      return
    }
    if (!offering) return
    event.stopPropagation()
    toggle()
  }} onContextMenu={full ? (event) => event.stopPropagation() : undefined} onClickCapture={(event) => {
    if (moved.current) { event.preventDefault(); event.stopPropagation(); moved.current = false }
  }} onMouseDown={(event) => {
    // A middle-button pan isn't the browser's autoscroll.
    if (event.button === 1 && pans(event)) event.preventDefault()
  }} onPointerDown={(event) => {
    moved.current = false
    if (!pans(event)) return
    event.preventDefault()
    dragging.current = { id: event.pointerId, x: event.clientX, y: event.clientY, from: camera }
    event.currentTarget.setPointerCapture(event.pointerId)
  }} onPointerMove={(event) => {
    const start = dragging.current
    if (start?.id === event.pointerId) {
      if (Math.hypot(event.clientX - start.x, event.clientY - start.y) > 4) moved.current = true
      setCamera(bound({ ...start.from, x: start.from.x + event.clientX - start.x, y: start.from.y + event.clientY - start.y }))
    }
  }} onPointerUp={end} onPointerCancel={end} onLostPointerCapture={end}>
    <div ref={stack} className="focus-stack">
      <div ref={frame} className="focus-frame" style={{ width: width || "100%", height: height || "100%" }}>
        <div
          className="focus-image-transform"
          data-pixelated={pixelated || undefined}
          data-crop-stage={cropping && cropStage ? (cropStage.dragging ? "dragging" : "settled") : undefined}
          style={
            cropping && cropStage
              ? {
                  transformOrigin: "0 0",
                  transform: `translate(${cropStage.tx * 100}%, ${cropStage.ty * 100}%) scale(${cropStage.scale})`,
                }
              : { transform: fitted ? `translate(${shown.x}px, ${shown.y}px) scale(${shown.scale})` : "none" }
          }
        >
          {children}
        </div>
        {/* Over the frame, at its size, never zoomed: an orbit's bar, a picture's Edit. */}
        <div ref={setOverlay} className="focus-overlay" />
        {/* In the frame's bottom right, its own (cl-958): held to the frame, not the window, and not scaled with what's zoomed. */}
        {zoomable && <div className="focus-image-zoom canvas-control" role="toolbar" aria-label="Image zoom">
          {camera.scale > 1 && <button type="button" className="tb fit" aria-label="Fit to frame" title="Fit to frame (double-click)" onClick={reset}>Fit</button>}
          <button type="button" className="tb" aria-label="Zoom out image" disabled={camera.scale <= 1} onClick={() => zoom(0.8, true)}>−</button>
          <button type="button" className="tb" aria-label="Zoom in image" disabled={camera.scale >= most} onClick={() => zoom(1.25, true)}>+</button>
        </div>}
      </div>
      {given && !full && into && createPortal(given, into)}
      {under && <div ref={underEl} className="focus-under canvas-control" style={full ? undefined : { width: width || "100%" }}>{under}</div>}
      {below != null && !full && (
        <div ref={belowEl} className="focus-below canvas-control" data-open={open || undefined} style={{ width: belowWidth(open ? shut : width, room.width) || "100%", ...(open ? { height: room.height - above - GAP } : { maxHeight: room.height * BELOW_MOST || undefined }) }}>
          <div>
            {below}
          </div>
        </div>
      )}
      {cropping && <div ref={setCropBar} className="focus-crop-bar canvas-control" />}
    </div>
  </div></FullScreenContext.Provider></LayerContext.Provider></ResizeContext.Provider>
}

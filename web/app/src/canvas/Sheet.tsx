import { useEffect, useRef, useState } from "react"
import { useSignal } from "../ui/signal"
import { landscape, theme } from "../ui/theme"
import { useCanvasStore } from "./context"
import { useBoard } from "./board/context"
// The landscape's pictures, as paper.css has them (its package exports only that, so by path): decoded here before they're put on.
import hills from "../../node_modules/@cozy-creator/paper/landscape-hills.webp"
import hillsFill from "../../node_modules/@cozy-creator/paper/landscape-hills-fill.webp"
import meadow from "../../node_modules/@cozy-creator/paper/landscape-meadow.webp"
import meadowFill from "../../node_modules/@cozy-creator/paper/landscape-meadow-fill.webp"
import mountains from "../../node_modules/@cozy-creator/paper/landscape-mountains.webp"
import mountainsFill from "../../node_modules/@cozy-creator/paper/landscape-mountains-fill.webp"
import sky from "../../node_modules/@cozy-creator/paper/landscape-sky.webp"
import clouds from "../../node_modules/@cozy-creator/paper/sky-clouds.webp"

const ART = [clouds, sky, mountains, mountainsFill, hills, hillsFill, meadow, meadowFill]
/** Once decoded and revealed in this tab, switching projects keeps the landscape drawn instead of blanking back to cream. */
let artRevealed = false

/** What the paper's tiles all repeat on, so wrapping by it can't be seen. */
const PERIOD = 2048
/**
 * A background is laid out at a rung, each 4/3 of the one below, and its transform scales it by the rest: (0.75, 1]. Chrome rasters a layer
 * that will change its transform at the scale it first drew it, and never below 1: drawn larger it blurs, and drawn below 0.75 a 4K window
 * shows more of it than Chrome will raster, and parts go blank. A zoom across a rung lays out and draws that one layer again.
 *
 * The rung is the layer's `data-rung`, 4/3 to that power, which paper.css turns into `--rung`. A layer's inline style is its transform alone:
 * a custom property there makes Chrome restyle the layer whole each time the transform is set, and paint its pictures again, every frame of
 * a pan or a zoom (e2e 43174362261, 43184991423: the dark sheet, some 45 tiles a frame).
 */
const RUNG = 4 / 3
/** The rungs paper.css has, for every zoom (0.05 to 4). */
const [LOWEST, HIGHEST] = [-10, 5]
const stepOf = (scale: number) => Math.min(HIGHEST, Math.max(LOWEST, Math.ceil(Math.log(scale) / Math.log(RUNG) - 1e-9)))

/** What the canvas is drawn on: on paper a landscape unless it's hidden, else a sheet that goes where the canvas goes. */
export function Sheet() {
  const [now, shown] = [useSignal(theme), useSignal(landscape)]
  return now === "paper" && shown ? <Landscape /> : <World key={now} washed={now === "paper"} />
}

/** Paper's sky comes and goes down the sheet every 2048 px, and its clouds repeat on that: far out they'd be stripes. It's all on from here in, and gone from here out, the plain sheet under it. */
const WASHED = 0.6
const UNWASHED = 0.3

/**
 * The sheet, which goes where the canvas goes, at every zoom. The store is read here and the transform set by hand, so a pan renders nothing, and the sheet is on a
 * layer of its own, so it repaints nothing. On paper, a plain sheet is under it, the same paper without its sky: a zoom out fades the sky away by its layer's opacity.
 */
function World({ washed }: { washed: boolean }) {
  const viewport = useBoard()
  const store = useCanvasStore()
  const plain = useRef<HTMLDivElement>(null)
  const sheet = useRef<HTMLDivElement>(null)
  useEffect(() => {
    let [last, held, washing] = [viewport.getViewport(), NaN, -1]
    const place = ({ x, y, zoom }: typeof last) => {
      const freezeRung = !Number.isNaN(held) && Boolean(store.focusEntering.get() || store.focusedName.get() || store.restZoom !== null)
      const step = freezeRung ? held : stepOf(zoom)
      const period = PERIOD * zoom
      const wrap = (value: number) => (((value % period) + period) % period) - period
      for (const element of [plain.current, sheet.current]) {
        if (!element) continue
        if (step !== held) element.dataset.rung = String(step)
        element.style.transform = `translate3d(${wrap(x)}px, ${wrap(y)}px, 0) scale(${zoom / RUNG ** step})`
      }
      held = step
      const wash = Math.min(1, Math.max(0, (zoom - UNWASHED) / (WASHED - UNWASHED)))
      if (plain.current && sheet.current && wash !== washing) {
        // Only one is drawn but while it fades: the other, under all of it or under nothing, is hidden.
        sheet.current.style.opacity = String((washing = wash))
        sheet.current.style.visibility = wash > 0 ? "" : "hidden"
        plain.current.style.visibility = wash < 1 ? "" : "hidden"
      }
    }
    place(last)
    return viewport.subscribeCamera((view) => {
      if (view === last) return
      last = view
      place(view)
    })
  }, [viewport, store])
  return (
    <>
      {washed && <div ref={plain} className="paper-world paper-world-plain" aria-hidden="true" />}
      <div ref={sheet} className="paper-world" aria-hidden="true" />
    </>
  )
}

/**
 * The sky, mountains, hills and meadow (`@cozy-creator/paper`), each following the canvas by its own `--rate`: that of a pan across, and the
 * zoom to that power, so the farthest moves and grows least. A zoom scales each about where it's zoomed across and about the bottom of the
 * window up and down, where the land stays. Up and down a pan moves each by its `--rate-y`, eased to a stop `--reach` from where it began;
 * each has more of itself below than the one in front can uncover, and the sky reaches above the window (ui/paper.css), so no pan or zoom
 * leaves a gap. With reduced motion they hold still. A pan sets four transforms and draws nothing.
 */
function Landscape() {
  const viewport = useBoard()
  const store = useCanvasStore()
  const land = useRef<HTMLDivElement>(null)
  const art = useArtAfterBoxes(viewport, store)
  useEffect(() => {
    const whole = land.current
    if (!whole) return
    const layers = [...whole.children] as HTMLElement[]
    const read = (element: HTMLElement, name: string) => parseFloat(getComputedStyle(element).getPropertyValue(name))
    const [across, down] = [layers.map((layer) => read(layer, "--rate")), layers.map((layer) => read(layer, "--rate-y"))]
    // The land is laid out at its rung (paper.css: `--landscape-scale`), its tiles `--width` wide at 1; the sky at 1, its tiles the paper's.
    const widths = layers.map((layer) => read(layer, "--width"))
    const sky = widths.map((width) => Number.isNaN(width))
    const still = matchMedia("(prefers-reduced-motion: reduce)")
    const at = layers.map(() => 0)
    const steps = layers.map(() => NaN)
    let { x, y, zoom } = viewport.getViewport()
    let [size, reach, vertical] = [1, 1, 0]
    // A taller window draws it larger (paper.css), and lets it go further up and down.
    const measure = () => {
      size = read(whole, "--landscape-scale")
      reach = read(whole, "--reach") * size
      vertical = Math.max(-reach, Math.min(reach, vertical))
    }
    const place = () => {
      const eased = vertical - vertical ** 3 / (3 * reach * reach)
      // Freeze data-rung during Focus enter/stay/exit so the landscape scales on the GPU without CSS height/top layout shifts.
      const focusTransition = Boolean(store.focusEntering.get() || store.focusedName.get() || store.restZoom !== null)
      layers.forEach((layer, i) => {
        const scale = still.matches ? 1 : zoom ** across[i]
        const step = sky[i] ? 0 : focusTransition && !Number.isNaN(steps[i]) ? steps[i] : stepOf(scale)
        if (step !== steps[i]) layer.dataset.rung = String((steps[i] = step))
        const rung = RUNG ** step
        const period = (sky[i] ? PERIOD : widths[i] * size) * scale
        at[i] = ((at[i] % period) - period) % period
        layer.style.transform = `translate3d(${Math.round(at[i])}px, ${Math.round(down[i] * eased * scale)}px, 0) scale(${scale / rung})`
      })
    }
    measure()
    place()
    const resized = new ResizeObserver(() => {
      measure()
      place()
    })
    resized.observe(whole)
    const stop = viewport.subscribeCamera(({ x: nx, y: ny, zoom: nz }) => {
      if (nx === x && ny === y && nz === zoom) return
      if (!still.matches) {
        // A pan and a zoom are one move of the canvas: by k about the point it leaves where it was. Each layer moves by k to its rate
        // about that point: for a pan (k = 1), by its rate of it.
        const k = nz / zoom
        across.forEach((rate, i) => {
          const scaled = k ** rate
          at[i] = at[i] * scaled + (nx - k * x) * (Math.abs(1 - k) < 1e-9 ? rate : (1 - scaled) / (1 - k))
        })
        if (nz === zoom) vertical = Math.max(-reach, Math.min(reach, vertical + ny - y))
      }
      ;[x, y, zoom] = [nx, ny, nz]
      place()
    })
    return () => {
      stop()
      resized.disconnect()
    }
  }, [viewport, store])
  return (
    <div ref={land} className="paper-landscape" data-art={art || undefined} aria-hidden="true">
      <div className="paper-landscape-sky" />
      <div className="paper-landscape-mountains" />
      <div className="paper-landscape-hills" />
      <div className="paper-landscape-meadow" />
    </div>
  )
}

/**
 * The boxes come first: the landscape's pictures are decoded once the boxes' first frame is drawn (or the project's first read found none), off
 * that frame's way, and only then put on, fading in over the cream (paper.css). Decoded and rastered with the boxes, they held the boxes' first
 * frame back some 90 ms (e2e 43691308549: ~150 ms of decoding and ~150 ms of raster on the raster threads).
 */
function useArtAfterBoxes(viewport: ReturnType<typeof useBoard>, store: ReturnType<typeof useCanvasStore>): boolean {
  const [shown, setShown] = useState(artRevealed)
  useEffect(() => {
    if (artRevealed) {
      setShown(true)
      return
    }
    let [over, frame, waiting] = [false, 0, true]
    // No project, nothing to wait for; else its first read is in and the renderer has presented its boxes, or the project has none.
    const boxesDrawn = () => !store.projectId || (store.hasRead && (store.empty || viewport.hasDrawn))
    const begin = () => {
      if (!waiting || !boxesDrawn()) return
      waiting = false
      stop()
      // The frame they're in is drawn by the second frame from here.
      frame = requestAnimationFrame(() => {
        frame = requestAnimationFrame(() => {
          const decoded = ART.map((src) => {
            const image = new Image()
            // Ahead of the pictures, which load at low priority: three tabs opening at once held these 250 ms behind ~380 (cl-1018).
            image.fetchPriority = "high"
            image.src = src
            return image.decode().catch(() => {})
          })
          void Promise.all(decoded).then(() => {
            artRevealed = true
            if (!over) setShown(true)
          })
        })
      })
    }
    const stops = [store.names.subscribe(begin), viewport.subscribeDrawn(begin)]
    const stop = () => stops.forEach((one) => one())
    begin()
    return () => {
      over = true
      stop()
      cancelAnimationFrame(frame)
    }
  }, [viewport, store])
  return shown
}

/**
 * The dots' step on the canvas, their size on screen, and the least step on screen: a step smaller doubles, so far out every 2nd, 4th… is drawn, each one
 * of the dots nearer in. They're half a step off the canvas's origin, so not on the round numbers boxes are put at.
 */
const GAP = 24
const DOT = 2
const LEAST = 12
/** How far above and below a row of dots its band reaches: the dot and its softened edge. */
const ROW = 3

/**
 * The dots, over what the canvas is drawn on and under every box, the same size at every zoom. They're on a layer of their own that a pan
 * moves by less than a step, so a pan draws none of them. A zoom draws them again. Scaled, the layer would be filtered each frame of a pan,
 * and kept on a layer through a zoom it's drawn slower (e2e 43144421327). The pattern fills only a band along each row of dots, so a zoom draws at most half of the layer, not all of it
 * (e2e 43177889306: 370 → 210 ms of raster a second). The layer is a step at the most zoom (4) wider and taller than the window: `.canvas-dots`.
 */
export function Dots() {
  const viewport = useBoard()
  const layer = useRef<SVGSVGElement>(null)
  const cell = useRef<SVGPatternElement>(null)
  const dot = useRef<SVGCircleElement>(null)
  const rows = useRef<SVGPathElement>(null)
  useEffect(() => {
    const svg = layer.current
    if (!svg) return
    let [last, step, wide, tall] = [viewport.getViewport(), 0, 0, 0]
    const place = ({ x, y, zoom }: typeof last) => {
      if (!cell.current || !dot.current || !rows.current) return
      let gap = GAP * zoom
      while (gap < LEAST) gap *= 2
      if (gap !== step) {
        step = gap
        for (const at of ["width", "height"]) cell.current.setAttribute(at, String(gap))
        for (const at of ["cx", "cy"]) dot.current.setAttribute(at, String(gap / 2))
        let bands = ""
        for (let at = gap / 2 - ROW; at < tall; at += gap) bands += `M0 ${at.toFixed(2)}h${wide}v${2 * ROW}H0z`
        rows.current.setAttribute("d", bands)
      }
      // The layer on a whole pixel, so a pan doesn't soften the dots.
      const wrap = (value: number) => Math.round(devicePixelRatio * ((((value % gap) + gap) % gap) - gap)) / devicePixelRatio
      const off = (GAP / 2) * zoom - gap / 2
      svg.style.transform = `translate3d(${wrap(x + off)}px, ${wrap(y + off)}px, 0)`
    }
    const measured = new ResizeObserver(([{ contentRect }]) => {
      ;[wide, tall, step] = [Math.ceil(contentRect.width), Math.ceil(contentRect.height), 0]
      place(last)
    })
    measured.observe(svg)
    const stop = viewport.subscribeCamera((view) => {
      if (view === last) return
      last = view
      place(view)
    })
    return () => {
      stop()
      measured.disconnect()
    }
  }, [viewport])
  return (
    <svg ref={layer} className="canvas-dots" aria-hidden="true">
      <pattern ref={cell} id="canvas-dots" patternUnits="userSpaceOnUse">
        <circle ref={dot} r={DOT / 2} />
      </pattern>
      <path ref={rows} fill="url(#canvas-dots)" shapeRendering="crispEdges" />
    </svg>
  )
}

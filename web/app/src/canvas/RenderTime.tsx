import { AnimatePresence, m } from "framer-motion"
import { useEffect, useRef } from "react"
import { Icon } from "../ui/Icon"
import { POPOVER_TRANSITION } from "../ui/motion"
import { useSignal } from "../ui/signal"
import type { NodeRecord } from "./CanvasStore"
import { settingsOf, settingWords } from "./chosen"
import { useCanvasStore } from "./context"
import { CloseInPlace, RenderOnNew, useClosesInPlace } from "./RenderOnNew"

/** A render this long or longer shows how long it takes; a shorter one needs no estimate (Paul, 11-15). */
const SHOWN_MS = 15_000
/** What's typed settles this long before the estimate is asked again. */
const SETTLE_MS = 600

/** `about 40 s`, `about 6 min`, `about 1.5 h`: as Calcifer says a time. */
export function about(ms: number): string {
  const seconds = ms / 1000
  if (seconds < 90) return `about ${Math.max(1, Math.round(seconds))} s`
  if (seconds < 90 * 60) return `about ${Math.round(seconds / 60)} min`
  return `about ${(seconds / 3600).toFixed(1)} h`
}

/** Beside Render: how long a render of it runs where it would go now, from 15 s, and Slow here when a rented GPU runs it far faster
 *  (cl-1004). Asked of Calcifer while it shows, and again once what's typed settles, a take lands or the machines change. */
export function RenderTime({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  const estimates = useSignal(store.estimates)
  const machines = useSignal(store.machineSet)
  const asked = JSON.stringify([view.asset?.tool, view.asset?.fields, view.asset?.prefixes?.length])
  const initialFor = useRef<string | null>(null)
  // biome-ignore lint/correctness/useExhaustiveDependencies: asked again when what it renders, or where, changes
  useEffect(() => {
    if (initialFor.current !== name) {
      initialFor.current = name
      void store.estimate(name)
      return
    }
    const later = setTimeout(() => void store.estimate(name), SETTLE_MS)
    return () => clearTimeout(later)
  }, [store, name, asked, machines])
  const tools = useSignal(store.tools)
  // What a video costs goes by its length, so that stands beside Render whoever chose it.
  const length = settingsOf(view, tools).find(({ field }) => field.unit === "s")
  const video = length && `${settingWords(length.field, length.value)} video`
  // Until the words are read, the length and the time are nobody's to name.
  const unread = view.ui.reading === "now" ? "reading your words…" : view.ui.reading ? "reads your words first" : undefined
  const estimate = estimates.get(name)
  const runMs = estimate?.run_ms != null && estimate.run_ms >= SHOWN_MS ? estimate.run_ms : undefined
  const faster = Boolean(estimate?.faster)
  if (runMs === undefined && !faster && !video && !unread) return null
  const machine = estimate?.machine === "local" ? "this computer" : estimate?.machine
  const where = estimate?.card ? `${machine}'s ${estimate.card}` : machine
  return (
    <span className="render-notes">
      {(runMs !== undefined || video || unread) && (
        <span className="render-time" role="note" aria-label="Render time" title={runMs !== undefined && !unread ? `Typical time on ${where}, once it starts` : undefined}>
          {unread ?? [video, runMs !== undefined && about(runMs)].filter(Boolean).join(" · ")}
        </span>
      )}
      {faster && (
        <button
          type="button"
          className={`slow-here canvas-control ${view.ui.slowOpen ? "on" : ""}`}
          data-box={name}
          aria-expanded={Boolean(view.ui.slowOpen)}
          onClick={() => store.patchUi(name, { slowOpen: !view.ui.slowOpen || undefined })}
        >
          <Icon name="warning" />
          Slow here
        </button>
      )}
    </span>
  )
}

/** Slow here, opened under the box's fields: how long it takes where it would go against a rented GPU, then Render on a new rental of the
 *  card the person picks, its price asked for this render and agreed in place (cl-1004, cl-1066, cl-1548). Closes on its ✕, Escape, or a click whose press began outside it. */
export function SlowNotice({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  const estimates = useSignal(store.estimates)
  const faster = estimates.get(name)?.faster
  const own = useRef<HTMLDivElement>(null)
  const open = Boolean(view.ui.slowOpen && faster)
  const close = () => store.patchUi(name, { slowOpen: undefined })
  useClosesInPlace(open, (element) => Boolean(own.current?.contains(element) || element.closest(".slow-here")?.getAttribute("data-box") === name), close)
  return (
    <AnimatePresence>
      {open && faster && (
        <m.div
          key="slow-notice"
          ref={own}
          className="status slow-notice canvas-control"
          role="group"
          aria-label="Slow here"
          initial={{ opacity: 0, y: -6, scale: 0.98 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          exit={{ opacity: 0, y: -4, scale: 0.98 }}
          transition={POPOVER_TRANSITION}
        >
          <p>{faster.line}</p>
          <RenderOnNew name={name} onDone={close} />
          <CloseInPlace onClose={close} />
        </m.div>
      )}
    </AnimatePresence>
  )
}

import { AnimatePresence, m } from "framer-motion"
import { useEffect, useRef, useState } from "react"
import type { BoxEstimate, With } from "../api/calcifer"
import { useConnection } from "../app/Connection"
import { Icon } from "../ui/Icon"
import { about } from "../panels/format"
import { POPOVER_TRANSITION } from "../ui/motion"
import { useSignal } from "../ui/signal"
import type { NodeRecord } from "./CanvasStore"
import { useCanvasStore } from "./context"
import { fieldsOf } from "./controls"
import { useRewrite } from "./EnhancedPromptDrawer"
import { lengthNotChosen } from "./inferredParams"
import { CloseInPlace, RenderOnNew, useClosesInPlace } from "./RenderOnNew"
import { valuesOf } from "./shown"

/** A render this long or longer shows how long it takes; a shorter one needs no estimate (Paul, 11-15). */
const SHOWN_MS = 15_000
/** What's typed settles this long before the estimate is asked again. */
export const SETTLE_MS = 600

/** An estimate's time, from 15 s, or that nothing says. `length`: for a video of how many seconds, where that isn't chosen yet. */
export function TimeNote({ estimate, length }: { estimate?: BoxEstimate; length?: number }) {
  if (!estimate) return null
  const machine = estimate.machine === "local" ? "this computer" : estimate.machine
  const where = estimate.card ? `${machine}'s ${estimate.card}` : machine
  if (estimate.run_ms == null) {
    return estimate.faster ? null : (
      <span className="render-time" role="note" aria-label="Render time" title={`Nothing has timed it on ${where} yet`}>
        No time known yet
      </span>
    )
  }
  if (estimate.run_ms < SHOWN_MS) return null
  return (
    <span className="render-time" role="note" aria-label="Render time" title={`Typical time on ${where}, once it starts${length === undefined ? "" : `. The length is chosen from your prompt as it's rewritten, and a longer video takes longer`}`}>
      {about(estimate.run_ms)}{length !== undefined && ` for ${length} s`}
    </span>
  )
}

/** How long what's made of a finished take runs where it would go, or on a card for rent where no machine here can run it. */
export function ActionTime({ name, made }: { name: string; made: With }) {
  const { client } = useConnection()
  const store = useCanvasStore()
  const [estimate, setEstimate] = useState<BoxEstimate>()
  useEffect(() => {
    let over = false
    const box = store.get(name)
    if (!store.projectId || !box) return
    void client.fit(store.projectId, [box.serverName ?? box.localName], made).then((fit) => !over && setEstimate(fit.estimates?.[0]), () => {})
    return () => {
      over = true
    }
  }, [client, store, name, made])
  return estimate?.faster ? <p>{estimate.faster.line}</p> : <TimeNote estimate={estimate} />
}

/** Beside Render: how long a render of it runs where it would go now, from 15 s, and Slow here when a rented GPU runs it far faster
 *  (cl-1004). Asked of Calcifer while it shows, and again once what's typed settles, a take lands or the machines change. */
export function RenderTime({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  const estimates = useSignal(store.estimates)
  const machines = useSignal(store.machineSet)
  const tools = useSignal(store.tools)
  const { enhancerMode, entry } = useRewrite(name, view)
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
  const estimate = estimates.get(name)
  const faster = Boolean(estimate?.faster)
  if (!estimate || (estimate.run_ms != null && estimate.run_ms < SHOWN_MS && !faster)) return null
  // Its length comes from its prompt as it's rewritten: until then the time holds for the length named beside it (cl-1844).
  const length = enhancerMode === "off" ? undefined : lengthNotChosen(view.asset ? fieldsOf(view.asset, tools) : [], valuesOf(view), entry?.inferred_params)
  return (
    <span className="render-notes">
      <TimeNote estimate={estimate} length={length} />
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

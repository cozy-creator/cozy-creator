import { m } from "framer-motion"
import { useEffect, useLayoutEffect, useRef, useState } from "react"
import type { BoxEstimate, ToolField, With } from "../api/calcifer"
import { useConnection } from "../app/Connection"
import { Icon } from "../ui/Icon"
import { POPOVER_TRANSITION } from "../ui/motion"
import { useSignal } from "../ui/signal"
import { type Bound, FieldControl } from "./AssetEdit"
import { ClipRange } from "./ClipRange"
import { useCanvasStore, useElement } from "./context"
import { type Acting, sizeField, takeIn, upscales } from "./finished"
import { isFieldRelevant } from "./fieldOptions"
import { FPS } from "./ranges"
import { CloseInPlace, useClosesInPlace } from "./RenderOnNew"
import { SETTLE_MS, TimeNote } from "./RenderTime"
import { versionIn } from "./versions"
import "./TakeActionPanel.css"

const TEXT = ["prompt", "words"]
const DRAWN = [...TEXT, "number", "choice", "toggle", "slot"]
const NOTHING: Record<string, unknown> = {}
/** A part of a clip, which is picked on the clip itself. */
const PART = ["start_s", "end_s"]

/** What a button on a finished take still asks: its tool's own fields, how long it takes, and Render. The box's own stay as they are (cl-1912). */
export function TakeActionPanel() {
  const store = useCanvasStore()
  const acting = useSignal(store.acting)
  return acting ? <Panel key={`${acting.name}:${acting.number}:${acting.action.tool.id}`} {...acting} /> : null
}

function Panel({ name, number, action, x, y }: Acting) {
  const { client } = useConnection()
  const store = useCanvasStore()
  const view = useElement(name)
  const own = useRef<HTMLDivElement>(null)
  const kept = store.askingOf(name, number, action.tool.id)
  const typed = useSignal(store.asking).get(kept)?.fields ?? NOTHING
  const setTyped = (change: (now: Record<string, unknown>) => Record<string, unknown>) => store.setAsking(kept, name, change(store.asking.get().get(kept)?.fields ?? NOTHING))
  const [estimate, setEstimate] = useState<BoxEstimate>()
  const [at, setAt] = useState({ left: x, top: y })
  const { tool, field: takes } = action
  const version = versionIn(view?.asset, number)
  const main = version?.main
  // An upscale asks for its size alone.
  const larger = upscales(tool)
  const size = larger ? sizeField(tool) : undefined
  const oneSize = size?.options?.length === 1 ? size.words?.[String(size.options[0])] : undefined
  const frames = Math.round(((main?.duration_ms ?? 0) / 1000) * FPS)
  const part = frames > 0 && PART.every((name) => tool.fields.some((field) => field.field === name))
  const fields = takeIn(tool, takes, `<self.${number}>`, { ...(part && { start_s: 0, end_s: frames / FPS }), ...action.sets, ...(size && { [size.field]: size.default }), ...typed })
  const drawn = tool.fields.filter((field) =>
    DRAWN.includes(field.type) && !(larger && TEXT.includes(field.type) && !field.required) && !field.hidden && field.field !== "seed" && !(part && PART.includes(field.field)) &&
    (field.field !== takes || field.type === "prompt") && isFieldRelevant(field, tool.fields, fields))
    .filter((field) => !(oneSize && field.field === size?.field))
    .map((field) => (field.field === size?.field ? size : field))
    .map((field) => (field.field in action.sets ? { ...field, default: action.sets[field.field] as ToolField["default"] } : field))
  const made: With = { tool: tool.id, fields, ...(larger && { of: version?.id }) }
  const missing = tool.fields.find((field) => field.required && field.default == null && fields[field.field] == null)
  const close = () => store.acting.set(null)
  useClosesInPlace(true, (element) => Boolean(own.current?.contains(element) || element.closest(".name-menu, .slot-picker-menu")), close)
  useLayoutEffect(() => {
    const box = own.current?.getBoundingClientRect()
    if (box) setAt({ left: Math.max(8, Math.min(x, window.innerWidth - box.width - 8)), top: Math.max(8, Math.min(y, window.innerHeight - box.height - 8)) })
  }, [x, y, drawn.length, estimate])
  useEffect(() => {
    const before = document.activeElement
    own.current?.querySelector<HTMLElement>("[contenteditable=true], input, select, .run")?.focus({ preventScroll: true })
    return () => {
      if (before instanceof HTMLElement && before.isConnected && (!document.activeElement || document.activeElement === document.body)) before.focus({ preventScroll: true })
    }
  }, [])
  const asked = JSON.stringify(fields)
  // biome-ignore lint/correctness/useExhaustiveDependencies: `asked` is `fields`
  useEffect(() => {
    let over = false
    const later = setTimeout(() => {
      const box = store.get(name)
      if (!store.projectId || !box) return
      void client.fit(store.projectId, [box.serverName ?? box.localName], made).then((fit) => !over && setEstimate(fit.estimates?.[0]), () => {})
    }, estimate ? SETTLE_MS : 0)
    return () => {
      over = true
      clearTimeout(later)
    }
  }, [client, store, name, tool.id, asked])
  if (!view?.asset || !main) return null
  const render = () => {
    if (missing) return
    close()
    store.run(name, { with: made, asking: kept })
  }
  const bound = (field: ToolField): Bound => {
    const write = (next: unknown) => setTyped((now) => ({ ...now, [field.field]: next }))
    return { value: typed[field.field], draft: write, write, save() {}, tool, submit: render, unset: () => setTyped(({ [field.field]: _, ...rest }) => rest) }
  }
  return (
    <m.div
      ref={own}
      className="take-action canvas-control"
      role="dialog"
      aria-label={`${action.label}: ${view.localName} v${number}`}
      style={at}
      initial={{ opacity: 0, y: -4 }}
      animate={{ opacity: 1, y: 0 }}
      transition={POPOVER_TRANSITION}
      onContextMenu={(event) => event.stopPropagation()}
    >
      <header>
        <h2>{action.label}</h2>
        <span className="muted">{view.localName} v{number}{oneSize && ` to ${oneSize}`}</span>
      </header>
      {part && (
        <ClipRange sha256={main.sha256} frames={frames} fps={FPS} width={320} label="Part to make anew"
          from={Math.round(Number(fields.start_s) * FPS)} to={Math.round(Number(fields.end_s) * FPS)}
          onSet={(from, to) => setTyped((now) => ({ ...now, start_s: from / FPS, end_s: to / FPS }))} />
      )}
      {drawn.map((field) => (
        <FieldControl key={field.field} name={name} field={field} bound={bound(field)} view={view} place={`with.${field.field}`} label={field.label} named={!["prompt", "words", "slot"].includes(field.type)} block />
      ))}
      <footer>
        <TimeNote estimate={estimate} />
        <button type="button" className="run" disabled={Boolean(missing)} title={missing ? `${missing.label} is needed` : action.does} onClick={render}>
          <Icon name="play" />
          Render
        </button>
      </footer>
      <CloseInPlace onClose={close} />
    </m.div>
  )
}

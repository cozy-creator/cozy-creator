import { useQuery } from "@tanstack/react-query"
import { type KeyboardEvent, type PointerEvent, type ReactNode, useEffect, useLayoutEffect, useRef, useState } from "react"
import type { ToolField } from "../api/calcifer"
import { runFullQuery } from "../api/queries"
import { useConnection } from "../app/Connection"
import { Icon } from "../ui/Icon"
import { here } from "../ui/inPlace"
import { useSignal } from "../ui/signal"
import { whyNotIn } from "./AssetEdit"
import { lookupTool } from "./autoRoute"
import { useCanvasStore } from "./context"
import { fieldsOf, mainText } from "./controls"
import { useRewrite } from "./EnhancedPromptDrawer"
import { lengthAsked } from "./inferredParams"
import type { GoesOnFrom } from "./CanvasStore"
import { Thumb } from "./Media"
import { useHeldMedia } from "./media/Thumb"
import { baseOf, slotFieldKey, slotPrefixOf, stripRolePrefix } from "./ranges"
import { SlotPicker, useCarriedOver } from "./SlotPicker"
import { valuesOf } from "./shown"
import type { NodeRecord } from "./state"
import { useTakeNow } from "./TakeProgress"
import { clockAt } from "./timeline/model"
import "./FocusLine.css"

const clock = (seconds: number) => clockAt(Math.round(seconds), 1)
const said = (seconds: number) => `${Math.round(seconds * 10) / 10} s`

/** Where each part of a video of `seconds` ends: its model makes `max` in one go, and each go more `adds` (`Tool.any_length`). */
export function partsOf(seconds: number, { max, adds }: Partial<Pick<ToolField, "max" | "adds">>): number[] {
  const goes = max && adds && seconds > max ? 1 + Math.ceil((seconds - max) / adds - 1e-6) : 1
  return Array.from({ length: goes }, (_, i) => (seconds * (i + 1)) / goes)
}

/** Seconds at `dx` pixels from where the end of the line was taken: under the pointer to the left, twice as long every 60 px to the right. */
export const pulled = (seconds: number, dx: number, width: number) => (dx < 0 ? seconds + (dx / width) * seconds : seconds * 2 ** (dx / 60))

/** A place at an end of the line for the picture that the video begins or ends with. It's said in the words, as it's typed there. */
function FramePlace({ name, view, field, prompt }: { name: string; view: NodeRecord; field: ToolField; prompt: ToolField }) {
  const store = useCanvasStore()
  useSignal(store.names)
  const at = useRef<HTMLSpanElement>(null)
  const last = slotFieldKey(field.field) === "last_frame"
  const mention = store.slotTargetsOf(name).get(slotFieldKey(field.field))
  const file = mention ? store.fileOf(mention, name) : null
  const refusal = (one: string) => whyNotIn(store, "image", one, name, field.label)
  const put = (next: string | null) => {
    const held = store.valueOf(name, prompt.field)
    const words = typeof held === "string" ? held : ""
    const token = next && `<${slotPrefixOf(field.field)}:${next}>`
    const first = last ? store.slotTargetsOf(name).get("first_frame") : undefined
    const bare = mention ? words.replace(new RegExp(`<${mention.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}>\\s?`), "") : words
    void store.setFields(name, { [prompt.field]: !token ? bare : first && bare.includes(`<${first}>`) ? bare.replace(`<${first}>`, `<${first}> ${token}`) : `${token} ${bare}`, ...(valuesOf(view)[field.field] != null ? { [field.field]: null } : {}) })
  }
  const take = (one: string) => {
    if (baseOf(one) === name) return
    const why = refusal(one)
    if (why) here(why)
    else put(one)
  }
  const over = useCarriedOver(at, name, take)
  const what = mention ? `${field.label}: ${stripRolePrefix(mention)}` : field.label
  return (
    <span ref={at} className={`fl-place ${mention ? "held" : ""} ${over ? (refusal(over) ? "refuses" : "over") : ""}`} data-place={field.field}>
      <SlotPicker name={name} view={view} field={field} held={mention ? [stripRolePrefix(mention)] : []} place={field.field} always label={what} title={mention ? what : `${field.label}: pick a picture, or let one go here`} className="fl-pick" onPick={(picked) => picked.forEach(take)}>
        {file && !file.absent ? <Thumb sha256={file.sha256} cardWidth={64} /> : <Icon name={last ? "last" : "first"} />}
      </SlotPicker>
      {mention && (
        <button type="button" className="fl-off canvas-control" aria-label={`Take the ${field.label.toLowerCase()} off`} title="Take it off" onClick={() => put(null)}>
          <Icon name="close" />
        </button>
      )}
    </span>
  )
}

/** One end that's pulled: `at` 's seconds, written when it's let go; the arrows move it a second, with Shift ten. */
function usePull(seconds: number, least: number, most: number, to: (dx: number) => number, set: (seconds: number) => void) {
  const from = useRef<{ x: number; id: number } | null>(null)
  const [now, setNow] = useState<number>()
  const within = (next: number) => Math.max(least, Math.min(most, Math.round(next)))
  const props = {
    role: "slider",
    tabIndex: 0,
    "aria-valuemin": least,
    "aria-valuemax": most,
    "aria-valuenow": now ?? seconds,
    "aria-valuetext": said(now ?? seconds),
    onPointerDown(event: PointerEvent<HTMLElement>) {
      if (event.button !== 0) return
      event.stopPropagation()
      event.currentTarget.setPointerCapture(event.pointerId)
      from.current = { x: event.clientX, id: event.pointerId }
    },
    onPointerMove(event: PointerEvent<HTMLElement>) {
      if (from.current?.id === event.pointerId) setNow(within(to(event.clientX - from.current.x)))
    },
    onPointerUp(event: PointerEvent<HTMLElement>) {
      if (from.current?.id !== event.pointerId) return
      const next = within(to(event.clientX - from.current.x))
      from.current = null
      setNow(undefined)
      if (now !== undefined && next !== seconds) set(next)
    },
    onPointerCancel() {
      from.current = null
      setNow(undefined)
    },
    onKeyDown(event: KeyboardEvent) {
      const step = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[event.key]
      if (!step) return
      event.preventDefault()
      event.stopPropagation()
      set(within(seconds + step * (event.shiftKey ? 10 : 1)))
    },
  }
  return { now, props }
}

/** The last picture of what stays, behind the words of a draft that goes on from it. */
export function SeamPicture({ from }: { from: GoesOnFrom }) {
  const { client } = useConnection()
  const project = useCanvasStore().projectId
  const element = useRef<HTMLVideoElement>(null)
  const held = useHeldMedia(project && from.path !== undefined ? client.file(project, from.path) : undefined)
  const at = Math.max(0, (from.out_frame - 1) / from.fps)
  useLayoutEffect(() => {
    if (held && element.current) held.show(element.current)
  }, [held])
  useEffect(() => {
    if (element.current?.readyState) element.current.currentTime = at
  }, [at])
  return (
    <div className="edit-target-backdrop" data-goes-on={from.out_frame} aria-hidden="true">
      <div className="edit-target-source">
        {held && <video ref={element} src={held.url} muted playsInline preload="auto" onLoadedMetadata={(event) => { event.currentTarget.currentTime = at }} />}
      </div>
    </div>
  )
}

/** A draft's time (cl-1927): how long the video gets, its parts where it's longer than its model makes in one go, and at its ends the places
 *  for the first and the last frame. Its length comes from the words until somebody pulls its end. One that goes on from a take has that
 *  before it, up to where it goes on. */
export function DraftLine({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  const { enhancerMode, entry } = useRewrite(name, view)
  const line = useRef<HTMLSpanElement>(null)
  const fields = view.asset ? fieldsOf(view.asset, tools) : []
  const values = valuesOf(view)
  const asked = lengthAsked(fields, values, entry?.inferred_params, enhancerMode === "off")
  const on = store.goesOnFrom(name)
  const from = on?.film
  const usual = typeof asked?.field.default === "number" ? asked.field.default : 5
  const seconds = asked?.seconds ?? usual
  const kept = from ? from.out_frame / from.fps : 0
  const full = from ? from.frames / from.fps : 0
  const wide = () => line.current?.getBoundingClientRect().width || 1
  const least = Math.max(1, asked?.field.min ?? 1)
  const most = (from ? undefined : asked?.field.longest) ?? asked?.field.max ?? 3600
  const write = (next: number | null) => asked && void store.setFields(name, { [asked.field.field]: next })
  // What's kept before it doesn't move with its end.
  const end = usePull(seconds, least, most, (dx) => (dx < 0 ? Math.max(least, seconds + (dx / wide()) * (kept + seconds)) : pulled(seconds, dx, wide())), write)
  const snap = lookupTool(tools, view.asset?.tool, "video")?.pickup
  const seam = usePull(kept, Math.ceil((snap?.first ?? 1) / (from?.fps ?? 24)), full, (dx) => kept + (dx / wide()) * (kept + seconds), (next) => {
    if (from) store.goOnAt(name, next >= full - 0.5 ? from.frames : Math.round(next * from.fps))
  })
  const prompt = mainText(fields)
  const frames = on || !prompt ? [] : fields.filter((field) => field.type === "slot" && ["first_frame", "last_frame"].includes(slotFieldKey(field.field)))
  if (!asked && !frames.length) return null
  const long = end.now ?? seconds
  const keeps = seam.now ?? kept
  // While an end is pulled the line keeps its measure, so that it's under the pointer.
  const measure = Math.max(kept + seconds, keeps + long)
  const share = (part: number) => `${(part / measure) * 100}%`
  const known = asked?.seconds !== undefined || end.now !== undefined
  const off = on && (
    <button type="button" className="fl-off canvas-control" aria-label={`Don't go on from ${on.called}`} title="Don't go on from it" onClick={() => store.goOnAt(name, null)}>
      <Icon name="close" />
    </button>
  )
  const back = enhancerMode === "off" ? `Its usual length, ${said(usual)}` : "Take the length from your words"
  const parts = partsOf(long, from ? {} : (asked?.field ?? {}))
  const by = end.now !== undefined ? "set" : asked?.by
  const label = (start: number, stop: number): ReactNode =>
    from ? (known ? `new, ${said(long)}` : "new")
    : !known ? "Its length comes from your words"
    : parts.length > 1 ? `${clock(start)}–${clock(stop)}`
    : by === "words" ? `${said(long)}, from your words`
    : said(long)
  const place = (key: string) => {
    const field = frames.find((held) => slotFieldKey(held.field) === key)
    return field && <FramePlace name={name} view={view} field={field} prompt={prompt!} />
  }
  return (
    <div className="fl-line" role="group" aria-label="How long it gets" data-by={by} data-seconds={known ? long : undefined}>
      {(known || from) && <span className="tl-time">{clock(keeps + (known ? long : 0))}</span>}
      {place("first_frame")}
      <span ref={line} className="fl-time">
        {from && (
          <span className="fl-kept" style={{ width: share(keeps) }}>
            <span className="fl-strip" style={{ width: `${(full / Math.max(keeps, 0.1)) * 100}%` }}>
              {from.path !== undefined && <Thumb sha256={from.sha256} cardWidth={480} strip={10} />}
            </span>
            <b>{on!.called}, stays</b>
            {off}
            <i className="fl-seam canvas-control" title="Pull it to go on from an earlier moment" aria-label="Where it goes on" {...seam.props} />
          </span>
        )}
        {on && !from && (
          <span className="fl-gone">
            {on.called} is gone
            {off}
          </span>
        )}
        {parts.map((stop, i) => (
          <span key={i} className="fl-part" style={{ width: `calc(${share(stop - (parts[i - 1] ?? 0))} - ${i || from ? 5 : 0}px)` }}>
            {label(parts[i - 1] ?? 0, stop)}
          </span>
        ))}
        {/* Beside the parts, not in the last: there's another last one as it's pulled. */}
        {asked && (
          <span className="fl-ends" style={{ width: share(keeps + long) }}>
            {by === "set" && end.now === undefined && (
              <button type="button" className="fl-back canvas-control" aria-label={back} title={back} onClick={() => write(null)}>
                <Icon name="close" />
              </button>
            )}
            <i className="fl-end canvas-control" title="Pull it to set the length" aria-label="Length" {...end.props} />
          </span>
        )}
      </span>
      {place("last_frame")}
    </div>
  )
}

/** The time of a video on its way with nothing of it to play yet: how long it gets, and how far it is, part by part. */
export function ComingLine({ view, run }: { view: NodeRecord; run?: number }) {
  const { mine, now } = useTakeNow(view, run)
  const parts = mine?.video_progress?.segments
  const share = (parts ? now.share : view.asset?.rendering) ?? 0
  const { client } = useConnection()
  const project = useCanvasStore().projectId
  const { data } = useQuery({ ...runFullQuery(client, project ?? "", run ?? 0, 0), enabled: Boolean(project) && run !== undefined })
  const input = data?.request?.input
  const length = parts?.length ? parts.at(-1)!.to_frame / mine!.video_progress!.fps : [input?.duration_s, input?.duration].find((held): held is number => typeof held === "number")
  return (
    <div className="fl-line" role="group" aria-label="How far it is">
      {length ? <span className="tl-time">{clock(length)}</span> : null}
      <span className="tl-line">
        {(parts ?? [{ from_frame: 0, to_frame: 1, status: "in_progress" as const }]).map((part) => (
          <i key={part.from_frame} data-part={part.status} style={{ flexGrow: part.to_frame - part.from_frame }}>
            <b style={{ width: `${part.status === "completed" ? 100 : part.status === "in_progress" ? share * 100 : 0}%` }} />
          </i>
        ))}
      </span>
    </div>
  )
}

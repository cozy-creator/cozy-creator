import { type PointerEvent, type ReactNode, useEffect, useLayoutEffect, useRef, useState } from "react"
import { createPortal } from "react-dom"
import { Icon } from "../../ui/Icon"
import { say } from "../../ui/notes"
import { useSignal } from "../../ui/signal"
import { compactAutoWords } from "../cardViewModel"
import { useCanvasStore } from "../context"
import { fieldsOf } from "../controls"
import { deepEqualDraftValue } from "../draftTakes"
import { EnhancedPromptDrawer } from "../EnhancedPromptDrawer"
import { MegapixelsBarControl } from "../MegapixelsControl"
import { caretToEnd, MentionText } from "../MentionText"
import { FPS, framesIn } from "../ranges"
import { ratioWords } from "../ratios"
import { RenderTime } from "../RenderTime"
import { takingOf, valueIn } from "../shown"
import { isRenderAsked, type NodeRecord } from "../state"
import { mentionsIn } from "../text"
import { ToolName } from "../ToolLine"
import { lay, timecode } from "./model"
import { Strip } from "./Monitor"
import { type Playback, Playhead, Ruler } from "./Player"
import { clock, dividedAs, lasts, lengthIn, partSaid, resized, retold, withoutShot, withShot } from "./shots"
import { CHANGED_S, doneOf, FIELD, isOneGo, markable, markedTo, type ShotsView, unrendered, withMark, type Writes } from "./shotsView"
import { useDivision } from "./useDivision"
import { type GenerationSpan, initialPlan, rateOf, type SourceTake, type VideoPlan } from "./videoPlan"
import "./Shots.css"

/** Which shot's words are in the field, or which part's of it. */
interface Picked {
  id?: string
  part?: number
}

type Of<K extends ShotsView["kind"]> = Extract<ShotsView, { kind: K }>
interface Drawn<K extends ShotsView["kind"]> {
  name: string
  view: NodeRecord
  shots: Of<K>
  /** Where Focus has its Render. */
  slot?: HTMLDivElement | null
}

/** Under a video's player in Focus: its timeline, and one field for the words of what's picked on it (cl-1746). */
export function Shots({ name, view, shots, slot }: Drawn<ShotsView["kind"]>) {
  if (shots.kind === "unreadable")
    return (
      <div className="tl shots-panel canvas-control" role="alert">
        <p className="shot-of">This timeline needs a newer editor. Its data is unchanged.</p>
      </div>
    )
  if (shots.kind === "write") return <Write name={name} view={view} shots={shots} slot={slot} />
  if (shots.kind === "change") return <Change name={name} view={view} shots={shots} slot={slot} />
  return <Making name={name} view={view} shots={shots} />
}

/** Whether the box still says of its timeline what was drawn: an edit from elsewhere isn't written over. */
function useUnchanged(view: NodeRecord) {
  const store = useCanvasStore()
  const drawn = valueIn(view, FIELD)
  return () => {
    const now = store.getById(view.id)
    if (!now || !store.active) return false
    if (deepEqualDraftValue(valueIn(now, FIELD), drawn)) return true
    say("This timeline has changed. Review the latest version before editing.")
    return false
  }
}

function Write({ name, view, shots, slot }: Drawn<"write">) {
  const store = useCanvasStore()
  const { plan, words, length, least, most, usual } = shots
  const fps = rateOf(plan)
  const unchanged = useUnchanged(view)
  const [picked, pick] = useState<Picked>({ id: plan.generate[0].id })
  const [blurred, setBlurred] = useState(0)
  // Whose length a person pulled: Qwen4 doesn't choose it.
  const pulled = useRef(new Set<string>())
  const at = Math.max(0, plan.generate.findIndex((shot) => shot.id === picked.id))
  const shot = plan.generate[at]
  const part = picked.part === undefined ? undefined : shot.segments?.[picked.part]
  const said = lengthIn(shot.prompt)
  const oneGo = isOneGo(plan, most)
  const unsaid = (held: GenerationSpan) => lengthIn(held.prompt) === undefined && !pulled.current.has(held.id) && lasts(held) === usual * fps

  function keep(next: VideoPlan, typing = false) {
    if (!unchanged()) return
    const [first] = next.generate
    const one = isOneGo(next, most)
    const wanted: Record<string, unknown> = { [words.field]: first.prompt }
    if (one) wanted[length.field] = unsaid(first) ? null : lasts(first) / fps
    // A timeline with a source is what's marked on a finished video: a plain shot leaves it.
    const held = valueIn(view, FIELD) as VideoPlan | null | undefined
    if (!one) wanted[FIELD] = next
    else if (held && !held.source) wanted[FIELD] = null
    const fields = Object.fromEntries(Object.entries(wanted).filter(([field, value]) => !deepEqualDraftValue(valueIn(view, field) ?? null, value ?? null)))
    if (!Object.keys(fields).length) return
    if (typing) for (const [field, value] of Object.entries(fields)) store.setDraft(name, field, value)
    else void store.setFields(name, fields)
  }

  const remove = (id: string) => {
    keep(withoutShot(plan, id))
    pick({})
  }

  // One go of its model needs no division, and is rewritten as it always was.
  const undivided = oneGo ? [] : plan.generate.filter((held) => held.prompt.trim() && !held.segments)
  const { state, warned } = useDivision(name, view.asset?.tool ?? "", undivided, unsaid, (asked, answer) => keep(dividedAs(plan, asked.id, answer, asked.start)))

  const silent = plan.generate.findIndex((held) => !held.prompt.trim())
  const why = unrendered(plan, shots)
  const ready = !why && (oneGo || silent < 0)
  const render = ready ? () => store.run(name) : undefined
  return (
    <>
      <div className="tl shots-panel canvas-control" aria-label="Timeline">
        <Track
          plan={plan}
          room={Math.max(plan.frames * 0.25, 20 * fps - plan.frames)}
          picked={picked}
          pick={pick}
          make={(frames) => {
            const id = crypto.randomUUID()
            if (frames) pulled.current.add(id)
            keep(withShot(plan, id, Math.max(least * fps, frames ?? usual * fps)))
            pick({ id })
          }}
          pull={(held, _side, frame) => {
            const seconds = Math.max(least, Math.round((frame - held.start) / fps))
            return resized(plan, held.id, seconds * fps)
          }}
          pulled={(held, next) => {
            pulled.current.add(held.id)
            keep(next)
          }}
          step={fps}
          remove={plan.generate.length > 1 ? remove : undefined}
        />
        <Words
          name={name}
          view={view}
          place={part ? `shot:${at + 1}:${picked.part! + 1}` : at ? `shot:${at + 1}` : words.field}
          of={`${shot.id}:${part ? picked.part : ""}`}
          picked={picked}
          value={part ? part.prompt : shot.prompt}
          field={words}
          label={part ? `What happens in part ${picked.part! + 1} of shot ${at + 1}` : `Shot ${at + 1}`}
          placeholder={plan.generate.length > 1 ? "What appears in this shot…" : "What appears: a 60 second shot of…"}
          onDraft={(typed) => keep(part ? partSaid(plan, shot.id, picked.part!, typed) : retold(plan, shot.id, typed, usual, least), true)}
          onSubmit={render}
          onBlur={() => setBlurred((n) => n + 1)}
        >
          {part ? (
            <>
              <button type="button" className="shot-back" onClick={() => pick({ id: shot.id })}>
                <Icon name="back" /> Shot {at + 1}
              </button>
              <span>
                Part {picked.part! + 1} of {shot.segments!.length} · {clock(part.start, fps)} – {clock(part.end, fps)}
              </span>
            </>
          ) : (
            <>
              <b>Shot {at + 1}</b>
              <span>
                {lasts(shot) / fps} s{said === lasts(shot) / fps ? ", from your words" : said && said < least && lasts(shot) === least * fps ? ", the shortest there is" : unsaid(shot) ? ", Auto" : ""}
              </span>
              {state?.id === shot.id && <span role="status">{state.is === "reading" ? "Qwen4 reads it…" : why ? "Qwen4 isn't free" : "Qwen4 isn't free: it's divided once it renders"}</span>}
              {plan.generate.length > 1 && (
                <button type="button" className="shot-back" onClick={() => remove(shot.id)}>
                  Remove
                </button>
              )}
            </>
          )}
        </Words>
        {warned(shot).map((warning) => (
          <p key={warning} className="shot-warned">
            <Icon name="warning" />
            {warning}
          </p>
        ))}
        {oneGo && view.asset?.tool && <EnhancedPromptDrawer quiet name={name} view={view} prompt={plan.generate[0].prompt} blurTick={blurred} />}
        <div className="shot-set">
          <ToolName name={name} plain />
          <Format name={name} view={view} />
          <MegapixelsBarControl name={name} view={view} />
        </div>
      </div>
      <RenderShots slot={slot} why={why} title={silent >= 0 && !oneGo ? `Shot ${silent + 1} says nothing yet` : undefined} long={`${Math.round(plan.frames / fps)} s`} onClick={render}>
        {!why && <RenderTime name={name} view={view} />}
      </RenderShots>
    </>
  )
}

/** The picture's format, small: Auto, or one its tool makes. */
function Format({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  const field = view.asset && fieldsOf(view.asset, tools).find((held) => held.type === "shape")
  if (!field) return null
  const value = store.valueOf(name, field.field)
  const ratios = (field.ratios ?? []).filter((ratio): ratio is string => typeof ratio === "string" && ratio.toLowerCase() !== "auto")
  const own = typeof value === "string" && value && !ratios.includes(value) ? [value] : []
  return (
    <select
      className="shot-format"
      aria-label="Format"
      title="Format"
      value={typeof value === "string" ? value : ""}
      onChange={(event) => (event.currentTarget.value ? void store.setField(name, field.field, event.currentTarget.value) : store.unshape(name, field.field))}
    >
      <option value="">{compactAutoWords(view)}</option>
      {[...own, ...ratios].map((ratio) => (
        <option key={ratio} value={ratio}>
          {ratioWords(ratio)}
        </option>
      ))}
    </select>
  )
}

function Change({ name, view, shots, slot }: Drawn<"change">) {
  const store = useCanvasStore()
  const { plan, take, mark, from, blocked } = shots
  const fps = rateOf(plan)
  const unchanged = useUnchanged(view)
  const playback = store.playbackOf(name, take.file.fps ?? FPS)
  const [picked, pick] = useState<Picked>({ id: mark?.id })
  const keep = (next: VideoPlan | null, typing = false) => {
    if (blocked && next) return
    if (!unchanged()) return
    if (typing) store.setDraft(name, FIELD, next)
    else void store.setField(name, FIELD, next)
  }
  const working = Boolean(view.ui.waiting || view.ui.queued || isRenderAsked(view) || view.asset?.making?.length || takingOf(view).length)
  const render =
    mark?.prompt.trim() && !blocked && !working
      ? () => {
          if (!deepEqualDraftValue(valueIn(view, FIELD), plan)) store.setDraft(name, FIELD, plan)
          store.run(name, { videoSpan: mark.id })
        }
      : undefined
  const range = mark && `${clock(mark.start, fps)} – ${clock(mark.end, fps)}`
  return (
    <>
      <div className="tl shots-panel canvas-control" aria-label="Timeline">
        <Track
          plan={plan}
          film={take}
          still={Boolean(blocked)}
          playback={playback}
          picked={picked}
          pick={pick}
          mark={(start, end) => {
            const drawn = withMark(plan, { start, end, id: crypto.randomUUID() })
            keep(drawn)
            pick({ id: drawn.generate[0].id })
          }}
          pull={(held, side, frame) => withMark(plan, markedTo(plan, held, side, frame))}
          pulled={(_, next) => keep(next)}
          step={1}
          remove={() => keep(null)}
        />
        {blocked ? (
          <p className="shot-of">{blocked}</p>
        ) : (
          <Words
            name={name}
            view={view}
            place="change"
            of="change"
            picked={picked}
            value={mark?.prompt ?? ""}
            label="What should change"
            placeholder="What should change: her shirt is green…"
            onDraft={(prompt) => keep(mark ? withMark(plan, { ...mark, prompt }) : withMark(plan, { ...markable(plan, playback.frame.get()), prompt }), true)}
            onSubmit={render}
          >
            {mark ? (
              <>
                <b>{plan.frames === lasts(mark) ? "All of it" : range}</b>
                <span>{+(lasts(mark) / fps).toFixed(1)} s</span>
                {from ? (
                  <>
                    <span>
                      changed from {from} by these words
                    </span>
                    <button type="button" className="shot-back" onClick={() => keep(withMark(initialPlan(take, 0), { ...markable(initialPlan(take, 0), mark.start) }))}>
                      Change v{take.number} instead
                    </button>
                  </>
                ) : (
                  <button type="button" className="shot-back" onClick={() => keep(null)}>
                    Remove
                  </button>
                )}
              </>
            ) : (
              <span>{plan.frames <= CHANGED_S.most * fps ? "All of it, or drag on the timeline to mark a part" : `Drag on the timeline to mark a part, up to ${CHANGED_S.most} s`}</span>
            )}
          </Words>
        )}
      </div>
      {mark && !blocked && (
        <RenderShots slot={slot} title={working ? "It renders already" : mark.prompt.trim() ? undefined : "Say what should change"} long={`${+(lasts(mark) / fps).toFixed(1)} s`} onClick={render} />
      )}
    </>
  )
}

/** While it's made: the same shots, those of their parts that are there plain, the others faint. The player above plays what's there. */
function Making({ name, view, shots: { plan } }: Omit<Drawn<"making">, "slot">) {
  const store = useCanvasStore()
  const playback = store.playbackOf(name, FPS)
  const film = useSignal(playback.length)
  // A run of several goes may say only how far the one in hand is.
  const there = Math.max(view.run?.video_progress?.completed_frames ?? 0, film)
  const [picked, pick] = useState<Picked>({ id: plan.generate[0]?.id })
  const shot = plan.generate.find((held) => held.id === picked.id) ?? plan.generate[0]
  const part = picked.part === undefined ? undefined : shot?.segments?.[picked.part]
  const parts = plan.generate.reduce((sum, held) => sum + (held.segments?.length ?? 1), 0)
  return (
    <div className="tl shots-panel canvas-control" aria-label="Timeline" data-making>
      <Track plan={plan} playback={playback} there={there} picked={picked} pick={pick} step={1} />
      <div className="shot-of">
        {parts > 1 && !plan.source && (
          <b role="status">
            {doneOf(plan.generate, there)} of {parts} parts done
          </b>
        )}
        <p className="shot-said">{part?.prompt ?? shot?.prompt}</p>
      </div>
    </div>
  )
}

/** The one text field, what it's of above it. It takes the keys whenever something is picked. */
function Words({
  name,
  view,
  place,
  of,
  picked,
  value,
  field,
  label,
  placeholder,
  onDraft,
  onSubmit,
  onBlur,
  children,
}: {
  name: string
  view: NodeRecord
  place: string
  of: string
  picked: Picked
  value: string
  field?: Writes["words"]
  label: string
  placeholder: string
  onDraft(said: string): void
  onSubmit?(): void
  onBlur?(): void
  children: ReactNode
}) {
  const store = useCanvasStore()
  useSignal(store.names)
  const own = useRef<HTMLDivElement>(null)
  // Opened on a finished video, its player keeps the keys until something is picked on it.
  const waits = useRef(!field)
  useEffect(() => {
    if (waits.current) {
      waits.current = false
      return
    }
    const box = own.current?.querySelector<HTMLElement>("[contenteditable]")
    if (!box) return
    box.focus({ preventScroll: true })
    caretToEnd(box)
  }, [picked])
  const missing = [...new Set([...(view.asset?.missing ?? []), ...mentionsIn(value).filter((mention) => store.mentionOf(mention, name)?.gone)])]
  return (
    <div ref={own} className="shot-words">
      <div className="shot-of">{children}</div>
      <MentionText
        key={`${store.activeDraftIdOf(name) ?? "live"}:${of}`}
        asset={name}
        place={place}
        field={field}
        label={label}
        value={value}
        placeholder={placeholder}
        missing={missing}
        thumbs={false}
        onDraft={onDraft}
        onSave={() => void store.save(name)}
        onSubmit={onSubmit}
        onBlur={onBlur}
      />
    </div>
  )
}

/** Render, where Focus has it: how long the video gets and about how long that takes beside it, or why it can't be made. */
function RenderShots({ slot, why, title, long, onClick, children }: { slot?: HTMLDivElement | null; why?: string; title?: string; long: string; onClick?: () => void; children?: ReactNode }) {
  if (!slot) return null
  return createPortal(
    <div className="focus-actions canvas-control">
      <span className="render-at render-shots">
        {why && <span className="render-why">{why}</span>}
        <span className="render-time" aria-label="Length">
          {long}
        </span>
        {children}
        <button type="button" className="run canvas-control" aria-label="Render" title={why ?? title ?? "Render"} disabled={!onClick} onClick={onClick}>
          <Icon name="play" />
          Render
        </button>
      </span>
    </div>,
    slot,
  )
}

interface TrackProps {
  plan: VideoPlan
  /** Empty frames after the last shot, for the next one. */
  room?: number
  /** The finished video under it. */
  film?: SourceTake
  playback?: Playback
  /** Nothing can be marked on it. */
  still?: boolean
  /** Its first frames that are there, while it's made. */
  there?: number
  picked: Picked
  pick(next: Picked): void
  /** The next shot: a click on the empty part, or as long as was dragged there. */
  make?(frames?: number): void
  /** A part marked on the film. */
  mark?(start: number, end: number): void
  pull?(shot: GenerationSpan, side: "start" | "end", frame: number): VideoPlan
  pulled?(shot: GenerationSpan, next: VideoPlan): void
  step: number
  remove?(id: string): void
}

/** The timeline: a ruler, the shots on it, and in a long one the parts it's made of as thin ticks. What's dragged shows as it goes and is
 *  written once, on release. */
function Track({ plan, room = 0, film, still, playback, there, picked, pick, make, mark, pull, pulled, step, remove }: TrackProps) {
  const row = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(0)
  const [drawn, setDrawn] = useState<{ plan?: VideoPlan; ghost?: { start: number; end: number } }>({})
  // What a release writes: the last move, whether it was drawn yet or not.
  const last = useRef(drawn)
  const draw = (next: typeof drawn) => {
    last.current = next
    setDrawn(next)
  }
  const hand = useRef<{ pointer: number; x: number; far: boolean } | null>(null)
  useLayoutEffect(() => {
    const el = row.current!
    const watch = new ResizeObserver(() => setWidth(el.clientWidth))
    watch.observe(el)
    setWidth(el.clientWidth)
    return () => watch.disconnect()
  }, [])
  const fps = rateOf(plan)
  // The scale stands still while something is dragged: it's the saved plan's.
  const frames = plan.frames + room
  const scale = width / frames
  const now = drawn.plan ?? plan
  const frameAt = (event: PointerEvent) => Math.max(0, Math.min(frames, (event.clientX - row.current!.getBoundingClientRect().left) / scale))
  const place = ({ start, end }: { start: number; end: number }) => ({ left: start * scale, width: (end - start) * scale })
  const seek = (frame: number) => playback?.seek(Math.max(0, Math.min(plan.frames - 1, Math.floor(frame))))
  const ghostOf = (event: PointerEvent, from: number) =>
    make ? { start: plan.frames, end: Math.max(plan.frames + step, Math.round(frameAt(event) / step) * step) } : { start: Math.min(from, frameAt(event)), end: Math.max(from, frameAt(event)) }
  const marks = Boolean(mark && !still && !plan.generate.length)

  const down = (event: PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || !scale || hand.current || (event.target as Element).closest("button, [role=slider]")) return
    event.currentTarget.setPointerCapture(event.pointerId)
    hand.current = { pointer: event.pointerId, x: event.clientX, far: false }
    if (!make) seek(frameAt(event))
  }
  const move = (event: PointerEvent<HTMLDivElement>) => {
    const held = hand.current
    if (held?.pointer !== event.pointerId) return
    if (Math.abs(event.clientX - held.x) > 4) held.far = true
    if (!held.far) return
    if (make || marks) draw({ ghost: ghostOf(event, (held.x - row.current!.getBoundingClientRect().left) / scale) })
    else seek(frameAt(event))
  }
  const up = (event: PointerEvent<HTMLDivElement>) => {
    const held = hand.current
    if (held?.pointer !== event.pointerId) return
    hand.current = null
    const ghost = held.far ? last.current.ghost : undefined
    draw({})
    if (make) return make(ghost && lasts(ghost))
    if (!ghost || !mark) return
    const start = { start: Math.floor(ghost.start), end: Math.floor(ghost.start) }
    const wanted = markedTo(plan, start, "end", Math.round(ghost.end))
    mark(wanted.start, wanted.end)
  }

  const handle = (shot: GenerationSpan, side: "start" | "end") => {
    if (!pull || !pulled) return null
    const value = now.generate.find((held) => held.id === shot.id)![side]
    return (
      <span
        className={`shot-handle ${side}`}
        role="slider"
        tabIndex={0}
        aria-label={side === "end" ? "Where it ends" : "Where it begins"}
        aria-valuenow={value}
        aria-valuemin={0}
        aria-valuemax={frames}
        aria-valuetext={step === 1 ? timecode(value, fps) : clock(value, fps)}
        onPointerDown={(event) => {
          if (event.button !== 0 || !scale) return
          event.preventDefault()
          event.stopPropagation()
          event.currentTarget.focus()
          event.currentTarget.setPointerCapture(event.pointerId)
          draw({ plan })
        }}
        onPointerMove={(event) => {
          if (!last.current.plan || !event.currentTarget.hasPointerCapture(event.pointerId)) return
          const next = pull(shot, side, Math.round(frameAt(event)))
          draw({ plan: next })
          const pulledTo = next.generate.find((held) => held.id === shot.id)!
          seek(side === "end" ? pulledTo.end - 1 : pulledTo.start)
        }}
        onPointerUp={() => {
          const next = last.current.plan
          draw({})
          if (next && !deepEqualDraftValue(next, plan)) pulled(shot, next)
        }}
        onLostPointerCapture={() => draw({})}
        onKeyDown={(event) => {
          const way = event.key === "ArrowLeft" ? -1 : event.key === "ArrowRight" ? 1 : 0
          if (!way) return
          event.preventDefault()
          event.stopPropagation()
          const next = pull(shot, side, shot[side] + way * step * (event.shiftKey ? 10 : 1))
          if (!deepEqualDraftValue(next, plan)) pulled(shot, next)
        }}
      >
        {drawn.plan && <b>{step === 1 ? timecode(value, fps) : `${lasts(now.generate.find((held) => held.id === shot.id)!) / fps} s`}</b>}
      </span>
    )
  }

  const file = film?.file
  const strip = file && lay([{ name: film.name, clip: film.name, path: file.path, sha256: file.sha256, width: file.width, height: file.height, field: "video", in: 0, out: plan.frames, holds: framesIn(file, fps) }], fps, scale).placed[0]
  return (
    <div
      className="tl-track shots"
      ref={row}
      tabIndex={-1}
      data-film={film ? "" : undefined}
      onKeyDown={(event) => {
        if ((event.target as Element).closest(".shot-face") && (event.key === "Delete" || event.key === "Backspace")) {
          event.preventDefault()
          event.stopPropagation()
          if (!event.repeat && picked.id) remove?.(picked.id)
        }
      }}
    >
      <div
        className="tl-rail"
        onPointerDown={(event) => {
          if (event.button !== 0 || !playback || !scale) return
          event.currentTarget.setPointerCapture(event.pointerId)
          seek(frameAt(event))
        }}
        onPointerMove={(event) => event.currentTarget.hasPointerCapture(event.pointerId) && seek(frameAt(event))}
      >
        {scale > 0 && <Ruler frames={Math.round(frames)} scale={scale} width={width} fps={fps} from={0} to={width} />}
      </div>
      <div className="shots-row" data-next={make ? "" : undefined} onPointerDown={down} onPointerMove={move} onPointerUp={up} onLostPointerCapture={() => {
        hand.current = null
        draw({})
      }}>
        {strip && scale > 0 && (
          <div className="shot-film">
            <Strip place={strip} scale={scale} />
          </div>
        )}
        {scale > 0 &&
          now.generate.map((shot, i) => {
            const on = shot.id === picked.id || (!picked.id && !i)
            const long = `${+(lasts(shot) / fps).toFixed(1)} s`
            return (
              <div key={shot.id} className="shot" data-on={on || undefined} data-there={there === undefined || shot.end <= there + 1 || undefined} style={place(shot)}>
                <button
                  type="button"
                  className="shot-face"
                  title={[long, shot.prompt].filter(Boolean).join(" · ")}
                  aria-pressed={on && picked.part === undefined}
                  aria-label={`${film ? "What's changed" : `Shot ${i + 1}`}, ${clock(shot.start, fps)} to ${clock(shot.end, fps)}`}
                  onClick={() => {
                    pick({ id: shot.id })
                    seek(shot.start)
                  }}
                >
                  <span>{shot.prompt.trim() || (film ? "Say what should change" : "Say what appears")}</span>
                  {lasts(shot) * scale > 150 && <i>{long}</i>}
                </button>
                {shot.segments && shot.segments.length > 1 && (
                  <div className="shot-parts">
                    {shot.segments.map((part, n) => (
                      <button
                        key={part.start}
                        type="button"
                        style={{ left: (part.start - shot.start) * scale, width: lasts(part) * scale }}
                        data-there={(there !== undefined && part.end <= there + 1) || undefined}
                        aria-pressed={on && picked.part === n}
                        aria-label={`Part ${n + 1}, ${clock(part.start, fps)} to ${clock(part.end, fps)}`}
                        title={part.prompt}
                        onClick={() => {
                          pick({ id: shot.id, part: n })
                          if (there === undefined || part.end <= there + 1) seek(part.start)
                        }}
                      />
                    ))}
                  </div>
                )}
                {on && film && handle(plan.generate[i], "start")}
                {on && plan.generate[i] && handle(plan.generate[i], "end")}
              </div>
            )
          })}
        {drawn.ghost && (
          <div className="shot ghost" style={place(drawn.ghost)}>
            <span>{+(lasts(drawn.ghost) / fps).toFixed(1)} s</span>
          </div>
        )}
        {make && !drawn.ghost && scale > 0 && (
          <span className="shot-next" style={{ left: now.frames * scale }}>
            + Next shot
          </span>
        )}
      </div>
      {playback && <Playhead playback={playback} scale={scale} />}
    </div>
  )
}

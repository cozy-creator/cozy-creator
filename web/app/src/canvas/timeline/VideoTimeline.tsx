import { useEffect, useLayoutEffect, useMemo, useRef, useState, type PointerEvent } from "react"
import { useConnection } from "../../app/Connection"
import type { ClipNow } from "../../api/calcifer"
import { say } from "../../ui/notes"
import { useSignal } from "../../ui/signal"
import type { CanvasStore, NodeRecord } from "../CanvasStore"
import { useCanvasStore } from "../context"
import { FocusFrame } from "../FocusFrame"
import { deepEqualDraftValue } from "../draftTakes"
import { MentionText } from "../MentionText"
import { onlyHere } from "../pageFiles"
import { FPS, framesIn } from "../ranges"
import { orbitOf, shownOf, takingOf, valueIn, viewedFailedVersion, watched } from "../shown"
import { isRenderAsked } from "../state"
import { mentionsIn } from "../text"
import { lay, type Layout, timecode } from "./model"
import { Monitor, Strip } from "./Monitor"
import { Playhead, Ruler, Transport, type Playback } from "./Player"
import { Preview } from "./Preview"
import { classifySavedPlan, digestOf, initialPlan, planAsV1View, rateOf, spanAt, splitAt, validPlanV1, type GenerationSpan, type SourceTake, type VideoPlan } from "./videoPlan"
import "./VideoTimeline.css"

const FIELD = "video_timeline"

function activeTake(view: NodeRecord): SourceTake | undefined {
  const file = shownOf(view)
  if (!file?.path || file.field !== "video" || file.absent || orbitOf(file) || !file.sha256) return
  const version = view.asset?.prefixes?.find((take) => take.number === file.number)
  return { name: view.localName, file, takeId: version?.id, number: file.number }
}

/** Active Timeline view when the user opens Timeline on an ordinary video. Player mode never mounts this view. */
export function videoView(view: NodeRecord, plays: boolean, inspectSource = false) {
  if (
    !view.ui.timelineOpen ||
    view.asset?.kind !== "video" ||
    view.asset.timeline ||
    view.ui.hereWords ||
    watched(view) ||
    viewedFailedVersion(view) ||
    onlyHere(shownOf(view)?.sha256) ||
    orbitOf(shownOf(view))
  ) {
    return
  }
  const saved = valueIn(view, FIELD)
  const take = activeTake(view)
  const classified = classifySavedPlan(saved)
  if (classified.kind === "invalid") return { invalid: true as const }
  if (classified.kind === "readonly_v2") {
    return { invalid: false as const, readonlyV2: true as const, direct: true as const, plan: classified.plan }
  }
  const seconds =
    [valueIn(view, "duration_s"), valueIn(view, "duration")]
      .map(Number)
      .find((n) => n > 0 && Number.isFinite(n)) ?? 5
  const original = initialPlan(take, seconds)
  // The wire format permits any order. Never sort the project snapshot in place.
  const plan = classified.kind === "editable_v1" ? planAsV1View(classified.plan) : original
  const matchesSource = Boolean(take && plan.source && plan.source.sha256 === digestOf(take.file))
  const differsFromSource = Boolean(plays && take && plan.source && !matchesSource)
  const showingTake = Boolean(differsFromSource && !inspectSource)
  const untrimmedSource = Boolean(
    plays &&
      matchesSource &&
      !plan.source?.in &&
      !plan.source?.at &&
      plan.source?.out === original.frames &&
      plan.frames === original.frames,
  )
  const direct = showingTake || untrimmedSource
  return { invalid: false as const, readonlyV2: false as const, plan, direct, take, differsFromSource, showingTake }
}

function sources(store: CanvasStore, view: NodeRecord, shown?: SourceTake) {
  const all: SourceTake[] = []
  const add = (name: string, number: number) => {
    const version = store.get(name)?.asset?.prefixes?.find((take) => take.number === number)
    const file = version?.main
    if (!file || !file.path || file.absent || file.field !== "video" || version.failure) return
    all.push({ name: name + "." + number, file, takeId: version.id, number })
  }
  for (const take of view.asset?.prefixes ?? []) add(view.localName, take.number)
  if (shown && !all.some((t) => t.takeId === shown.takeId && t.file.sha256 === shown.file.sha256)) all.unshift(shown)
  for (const item of store.videoTakes(view.localName)) add(item.name, item.number)
  return all
}

function track(plan: VideoPlan, file?: SourceTake) {
  const clips: ClipNow[] = []
  const gap = (frames: number) => {
    if (frames > 0) clips.push({ name: "Gap", clip: "", in: 0, out: frames })
  }
  const s = plan.source
  if (s && file) {
    gap(s.at)
    clips.push({
      name: file.name,
      clip: file.name,
      path: file.file.path,
      sha256: s.sha256,
      width: file.file.width,
      height: file.file.height,
      field: "video",
      in: s.in,
      out: s.out,
      holds: framesIn(file.file, rateOf(plan)),
    })
    gap(plan.frames - s.at - (s.out - s.in))
  } else gap(plan.frames)
  return lay(clips, rateOf(plan), 1)
}

type View = NonNullable<ReturnType<typeof videoView>>

export function VideoTimeline({
  view,
  mode,
  onInspectSource,
}: {
  view: NodeRecord
  mode: View
  onInspectSource: (open: boolean) => void
}) {
  if (mode.invalid) {
    return (
      <div className="tl canvas-control video-plan" role="alert">
        This timeline needs a newer editor. Its data is unchanged.
      </div>
    )
  }
  if (mode.readonlyV2) {
    const fps = rateOf(mode.plan)
    const duration = (mode.plan.frames / fps).toFixed(2)
    const shotCount = mode.plan.shots.length
    const clipCount = mode.plan.clips.length
    const v2Count = mode.plan.clips.filter((c) => c.track === "V2").length
    const audioCount = mode.plan.audio_tracks?.length ?? 0
    const editSourceCount = mode.plan.edit_sources?.length ?? 0
    return (
      <div className="tl canvas-control video-plan" role="region" aria-label="Video timeline v2 summary">
        <div className="tl-bar">
          <span className="plan-status">
            Multi-track v2 timeline (read-only preview) · {shotCount} {shotCount === 1 ? "shot" : "shots"} · {clipCount}{" "}
            {clipCount === 1 ? "clip" : "clips"}
            {v2Count > 0 ? ` (${v2Count} V2)` : ""}
            {editSourceCount > 0 ? ` · ${editSourceCount} source` : ""}
            {audioCount > 0 ? ` · ${audioCount} audio` : ""} · {duration} s ({mode.plan.frames} f @ {fps.toFixed(2).replace(/\.00$/, "")} fps)
          </span>
        </div>
        {mode.plan.shots.length > 0 && (
          <div className="plan-inputs">
            {mode.plan.shots.map((shot) => (
              <div key={shot.id} className="plan-status">
                <strong>{shot.label?.trim() || shot.id}</strong> ({shot.frames} f): {shot.prompt.trim() || "No prompt"}
              </div>
            ))}
          </div>
        )}
      </div>
    )
  }
  return <Timeline view={view} {...mode} onInspectSource={onInspectSource} />
}

function TimelineViewer({
  name,
  aspect,
  pixels,
  plan,
  fps,
  preview,
  layout,
  missingSource,
  src,
}: {
  name: string
  aspect: number
  pixels?: { width: number; height: number }
  plan: VideoPlan
  fps: number
  preview: Preview
  layout: Layout
  missingSource: boolean
  src?: SourceTake
}) {
  const store = useCanvasStore()
  const showing = useSignal(preview.showing)
  const ready = useSignal(preview.ready)
  const kept = useSignal(preview.kept)
  const activePlace = showing !== null ? layout.placed[showing] : undefined
  const clipPath = activePlace?.clip.path
  const pictured = Boolean(clipPath && !activePlace.clip.missing && (ready || kept?.path === clipPath))
  const remember = () => {
    const project = store.projectId
    if (!project || !store.active || store.focusedName.get() !== name) return
    const label = src?.number !== undefined ? `take${src.number}` : "preview"
    try {
      const { png, frame, aspect: capturedAspect } = preview.capture()
      const filename = `${name}_${label}_${frame == null ? "view" : "f" + frame}.png`
      const readyFile = png.then((blob) => new File([blob], filename, { type: "image/png" }))
      store.ports.placeFiles(
        { name: filename, aspect: capturedAspect, ready: readyFile },
        {
          saved: (savedName) => {
            if (!store.active || store.projectId !== project) return
            const sha256 = store.get(savedName)?.asset?.sha256
            say(`Remembered <${savedName}>`, undefined, { project, picture: sha256 ? { project, sha256 } : undefined })
          },
        },
        name,
      )
    } catch (error) {
      if (store.active) say("Couldn't remember this view", error, { project })
    }
  }
  return (
    <FocusFrame
      aspect={aspect}
      pixels={pixels}
      full
      under={<Transport playback={preview} frames={plan.frames} fps={fps} remember={remember} pictured={pictured} />}
    >
      <div className="tl-player" style={{ aspectRatio: aspect }}>
        <Monitor preview={preview} layout={layout} empty={false} />
        <PreviewGap plan={plan} playback={preview} missing={missingSource} />
      </div>
    </FocusFrame>
  )
}

function Timeline({
  view,
  plan,
  direct,
  take,
  differsFromSource,
  showingTake,
  onInspectSource,
}: {
  view: NodeRecord
  plan: VideoPlan
  direct: boolean
  take?: SourceTake
  differsFromSource: boolean
  showingTake: boolean
  onInspectSource: (open: boolean) => void
}) {
  const store = useCanvasStore()
  const { client } = useConnection()
  const names = useSignal(store.names)
  const [preview] = useState(() => new Preview(client, store.projectId))
  // A range a button just made takes the keys for its words. One selected by a click doesn't, so Delete still removes it.
  const [{ id: selected, typing }, pick] = useState<{ id?: string; typing?: boolean }>(() => ({ id: plan.generate.length === 1 ? plan.generate[0].id : undefined }))
  const select = (id?: string) => pick({ id })
  const name = view.localName
  const s = plan.source
  const fps = rateOf(plan)
  const player = store.playbackOf(name, take?.file.fps ?? FPS)
  const available = sources(store, view, take)
  const src = s && available.find((t) => (!s.take_id || s.take_id === t.takeId) && digestOf(t.file) === s.sha256)
  const file = src?.file
  const layout = track(plan, src)
  const playback: Playback = direct ? player : preview
  // Re-seek only when the source timing changes. Text edits never interrupt playback.
  useLayoutEffect(() => {
    if (direct) return
    preview.edit(layout, fps)
    preview.seek(Math.min(player.frame.get(), plan.frames - 1))
    return () => {
      const frame = preview.frame.get()
      preview.stop()
      player.seek(frame)
    }
  }, [preview, player, direct, fps, plan.frames, s?.at, s?.in, s?.out, file?.path])
  const aspect = file?.display_aspect || (file?.width && file.height ? file.width / file.height : 16 / 9)
  const pixels = file?.width && file?.height ? { width: file.width, height: file.height } : undefined
  const selectedSpan = plan.generate.find((span) => span.id === selected)
  const selectedIndex = selectedSpan ? plan.generate.indexOf(selectedSpan) : -1
  const spanMin = selectedIndex > 0 ? plan.generate[selectedIndex - 1].end : 0
  const spanMax = selectedIndex >= 0 && selectedIndex + 1 < plan.generate.length ? plan.generate[selectedIndex + 1].start : plan.frames
  const saved = valueIn(view, FIELD)
  const missingMentions = useMemo(() => {
    const list = new Set(view.asset?.missing ?? [])
    if (selectedSpan) {
      for (const mention of mentionsIn(selectedSpan.prompt)) {
        if (store.mentionOf(mention, name)?.gone) list.add(mention)
      }
    }
    return [...list]
  }, [view.asset?.missing, selectedSpan?.prompt, store, name, names])
  function write(next: VideoPlan | null, draft = false): boolean {
    const current = store.getById(view.id)
    if (!current || !store.active) return false
    const latest = valueIn(current, FIELD)
    if (classifySavedPlan(latest).kind === "readonly_v2") {
      say("This timeline uses multi-track v2 format and cannot be overwritten by the legacy editor.")
      return false
    }
    if (!deepEqualDraftValue(latest, saved)) {
      say("This timeline has changed. Review the latest version before editing.")
      return false
    }
    if (next && !validPlanV1(next)) {
      say("Choose a valid frame range without overlapping another edit.")
      return false
    }
    if (draft) store.setDraft(current.localName, FIELD, next)
    else void store.setField(current.localName, FIELD, next)
    return true
  }
  function add(cut: boolean, typing = true) {
    const cursor = Math.min(playback.frame.get(), plan.frames - 1)
    const result = splitAt(plan, cursor, cut)
    if (write(result.plan)) pick({ id: result.selected, typing })
  }
  function adjust(span: GenerationSpan, changes: Partial<GenerationSpan>, draft = false): boolean {
    return write({ ...plan, generate: plan.generate.map((v) => (v.id === span.id ? { ...v, ...changes } : v)) }, draft)
  }
  function remove() {
    if (write({ ...plan, generate: plan.generate.filter((v) => v.id !== selected) })) select(undefined)
  }
  function sourceChanged(index: number) {
    const next = available[index] && initialPlan(available[index], 0)
    if (next && plan.generate.length && Math.abs(rateOf(next) - fps) > 0.001) {
      return say("Choose a source at the timeline frame rate.")
    }
    if (
      write({
        ...plan,
        fps: next?.fps ?? plan.fps,
        source: next?.source,
        frames: next && !plan.generate.length ? next.frames : Math.max(plan.frames, next?.frames ?? 0),
      })
    ) {
      onInspectSource(true)
      select(undefined)
    }
  }
  function trim(changes: Partial<NonNullable<VideoPlan["source"]>>): boolean {
    if (!s) return false
    const source = { ...s, ...changes }
    const ok = write({ ...plan, source, frames: Math.max(plan.frames, source.at + source.out - source.in) })
    if (ok) onInspectSource(true)
    return ok
  }
  const end = Math.max(1, plan.generate.at(-1)?.end ?? 0, s ? s.at + s.out - s.in : 0)
  const blocked = !!(view.ui.waiting || view.ui.queued || isRenderAsked(view) || view.asset?.making?.length || takingOf(view).length)
  const canRender =
    selectedSpan &&
    src &&
    s &&
    !blocked &&
    selectedSpan.cut &&
    plan.generate.length === 1 &&
    selectedSpan.prompt.trim() &&
    fps === 24 &&
    s.at === 0 &&
    s.out - s.in === plan.frames &&
    selectedSpan.end - selectedSpan.start >= fps * 5 &&
    selectedSpan.end - selectedSpan.start <= fps * 15
  const submit = canRender && selectedSpan ? () => store.run(name, { videoSpan: selectedSpan.id }) : undefined
  const takeToggleLabel = showingTake ? "View source" : take?.number !== undefined ? `View take v${take.number}` : "View take"
  return (
    <>
      {!direct && (
        <TimelineViewer
          name={name}
          aspect={aspect}
          pixels={pixels}
          plan={plan}
          fps={fps}
          preview={preview}
          layout={layout}
          missingSource={!file}
          src={src}
        />
      )}
      <div
        className="tl canvas-control video-plan"
        aria-label="Video timeline"
        data-expanded="true"
        tabIndex={0}
        onKeyDown={(e) => {
          const target = e.target as Element
          if (target.closest("input, select, textarea, [contenteditable]")) return
          // A track or its buttons own Delete, even with no edit selected.
          // Keep focus here after removal so key repeat cannot reach the whole node.
          if (e.key === "Delete" || e.key === "Backspace") {
            e.preventDefault()
            e.stopPropagation()
            if (selectedSpan && !e.repeat) {
              e.currentTarget.focus()
              remove()
            }
            return
          }
          if (target.closest("button") || e.altKey || e.metaKey || e.ctrlKey) return
          if (e.key === " ") playback.toggle()
          else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
            playback.seek(Math.max(0, Math.min(plan.frames - 1, playback.frame.get() + (e.key === "ArrowLeft" ? -1 : 1))))
          } else if (e.key.toLowerCase() === "s") add(true, false)
          else return
          e.preventDefault()
          e.stopPropagation()
        }}
      >
        <div className="tl-bar">
          <button type="button" className="tb" title="Start a new shot here (S)" onClick={() => add(true)}>
            Add cut
          </button>
          <button type="button" className="tb" title="Change the prompt without a camera cut" onClick={() => add(false)}>
            Continue shot
          </button>
          {selectedSpan && (
            <button type="button" className="tb" onClick={remove}>
              Remove edit
            </button>
          )}
          {differsFromSource && take && (
            <button
              type="button"
              className="tb"
              title={showingTake ? "Preview the pinned timeline source instead of this take" : "Return to the selected take"}
              onClick={() => onInspectSource(showingTake)}
            >
              {takeToggleLabel}
            </button>
          )}
          <span className="sp" />
          <Position plan={plan} playback={playback} missing={!file} showingTake={showingTake ? take : undefined} />
          {!!saved && (
            <button
              type="button"
              className="tb"
              onClick={() => {
                if (write(null)) select(undefined)
              }}
            >
              Clear edits
            </button>
          )}
        </div>
        <Tracks
          plan={plan}
          playback={playback}
          selected={selected}
          select={select}
          source={src}
          add={add}
          commit={write}
          onSourceEdit={() => onInspectSource(true)}
        />
        <div className="plan-inputs">
          {selectedSpan ? (
            <>
              <Frames label="Start frame" value={selectedSpan.start} min={spanMin} max={selectedSpan.end - 1} set={(start) => adjust(selectedSpan, { start })} />
              <Frames label="End frame" value={selectedSpan.end} min={selectedSpan.start + 1} max={spanMax} set={(end) => adjust(selectedSpan, { end })} />
              <div key={selectedSpan.id} className="plan-prompt">
                <MentionText
                  key={selectedSpan.id}
                  asset={name}
                  place="video-span"
                  label="Span prompt"
                  value={selectedSpan.prompt}
                  placeholder={selectedSpan.cut ? "Describe this shot…" : "What changes in the same shot?"}
                  missing={missingMentions}
                  thumbs={false}
                  focus={typing}
                  onSubmit={submit}
                  onDraft={(prompt) => adjust(selectedSpan, { prompt }, true)}
                  onSave={() => void store.save(name)}
                />
              </div>
              <button
                type="button"
                className="tb primary"
                disabled={!submit}
                title={submit ? "Render a new take with this edit" : "Describe a single 5–15 second cut on a 24 fps source without gaps."}
                onClick={submit}
              >
                Render interval
              </button>
            </>
          ) : (
            <>
              <label>
                Source
                <select value={src ? available.indexOf(src) : s ? "" : "-1"} onChange={(e) => sourceChanged(Number(e.currentTarget.value))}>
                  {s && !src && (
                    <option value="" disabled>
                      Unavailable source
                    </option>
                  )}
                  <option value="-1">No source</option>
                  {available.map((v, i) => (
                    <option key={v.name} value={i}>
                      {v.name}
                    </option>
                  ))}
                </select>
              </label>
              {s && src && (
                <>
                  <Frames label="Source offset" value={s.at} min={0} set={(at) => trim({ at })} />
                  <Frames label="Source in" value={s.in} min={0} max={s.out - 1} set={(start) => trim({ in: start })} />
                  <Frames label="Source out" value={s.out} min={s.in + 1} max={framesIn(src.file, fps)} set={(out) => trim({ out })} />
                </>
              )}
              <Frames
                label="Total frames"
                value={plan.frames}
                min={end}
                set={(frames) => {
                  const ok = write({ ...plan, frames })
                  if (ok) onInspectSource(true)
                  return ok
                }}
              />
            </>
          )}
        </div>
      </div>
    </>
  )
}

function Frames({
  label,
  value,
  min,
  max = 2147483647,
  set,
}: {
  label: string
  value: number
  min: number
  max?: number
  set: (n: number) => boolean | void
}) {
  const [text, setText] = useState(() => String(value))
  const canceled = useRef(false)
  useEffect(() => {
    setText(String(value))
  }, [value])
  return (
    <label>
      {label}
      <input
        type="number"
        min={min}
        max={max}
        step="1"
        value={text}
        onChange={(e) => setText(e.currentTarget.value)}
        onKeyDown={(e) => {
          if (e.key === "Escape") {
            e.preventDefault()
            e.stopPropagation()
            canceled.current = true
            setText(String(value))
            e.currentTarget.blur()
          } else if (e.key === "Enter") {
            e.preventDefault()
            e.stopPropagation()
            e.currentTarget.blur()
          }
        }}
        onBlur={() => {
          if (canceled.current) {
            canceled.current = false
            return
          }
          const n = text.trim() === "" ? Number.NaN : Number(text)
          if (!Number.isInteger(n) || n < min || n > max) {
            setText(String(value))
            say(`Choose a whole frame between ${min} and ${max}.`)
          } else if (n !== value) {
            if (set(n) === false) setText(String(value))
          } else if (text !== String(value)) {
            setText(String(value))
          }
        }}
      />
    </label>
  )
}

function PreviewGap({ plan, playback, missing }: { plan: VideoPlan; playback: Playback; missing: boolean }) {
  const frame = useSignal(playback.frame)
  const s = plan.source
  if (s && frame >= s.at && frame < s.at + s.out - s.in) {
    return missing ? <p className="tl-empty">Source unavailable</p> : null
  }
  return <p className="tl-empty">{spanAt(plan, frame) ? "Awaiting generation" : "Empty frames"}</p>
}

function Position({
  plan,
  playback,
  missing,
  showingTake,
}: {
  plan: VideoPlan
  playback: Playback
  missing: boolean
  showingTake?: SourceTake
}) {
  const rawFrame = useSignal(playback.frame)
  if (showingTake) {
    const label = showingTake.number !== undefined ? `Take v${showingTake.number}` : "Selected take"
    return (
      <span className="plan-status">
        {label} · {timecode(rawFrame, showingTake.file.fps ?? rateOf(plan))}
      </span>
    )
  }
  const frame = Math.min(rawFrame, plan.frames - 1)
  const s = plan.source
  const source = s && frame >= s.at && frame < s.at + s.out - s.in
  const status = source
    ? missing
      ? "Unavailable"
      : spanAt(plan, frame)
        ? "Source preview · edit pending"
        : "Source"
    : spanAt(plan, frame)
      ? "Generation pending"
      : "Gap"
  return (
    <span className="plan-status">
      {status} · {timecode(frame, rateOf(plan))}
    </span>
  )
}

type Range = { start: number; end: number }
type Side = keyof Range
interface TrackProps {
  plan: VideoPlan
  playback: Playback
  selected?: string
  select(id?: string): void
  source?: SourceTake
  commit(next: VideoPlan): boolean
  add(cut: boolean): void
  onSourceEdit(): void
}

/** Dragging previews the range and seeks the player. Release makes one undoable write. */
function Tracks({ plan, playback, selected, select, source, commit, add, onSourceEdit }: TrackProps) {
  const trackEl = useRef<HTMLDivElement>(null)
  const [width, resize] = useState(0)
  const [draft, show] = useState<VideoPlan>()
  const gesture = useRef<{ pointer: number; x: number; base: VideoPlan; candidate: VideoPlan } | null>(null)
  useLayoutEffect(() => {
    const el = trackEl.current!
    const watcher = new ResizeObserver(() => resize(el.clientWidth))
    watcher.observe(el)
    resize(el.clientWidth)
    return () => watcher.disconnect()
  }, [])
  // An edit from a second tab can shift the index of the span being dragged.
  const dragging = gesture.current
  const now = draft && dragging && deepEqualDraftValue(dragging.base, plan) ? draft : plan
  const fps = rateOf(plan)
  const scale = width / plan.frames
  const s = now.source
  const clip = trackPlace(now, source, scale)
  const sourceRange = s && { start: s.at, end: s.at + s.out - s.in }
  const editRange = now.generate.find((item) => item.id === selected)
  function seek(e: PointerEvent) {
    if (e.button !== 0 || !scale) return
    const at = Math.floor((e.clientX - trackEl.current!.getBoundingClientRect().left) / scale)
    playback.seek(Math.max(0, Math.min(plan.frames - 1, at)))
  }
  const geometry = (r: Range) => ({ left: r.start * scale, width: (r.end - r.start) * scale })
  function handle(i: number, side: Side) {
    const item = i >= 0 ? plan.generate[i] : undefined
    const start = side === "start"
    const pin = plan.source
    if (!item && (!pin || !source)) return null
    const range = item ?? { start: pin!.at, end: pin!.at + pin!.out - pin!.in }
    const value = (item ? now.generate[i] : sourceRange)![side]
    const min = !start ? range.start + 1 : item ? plan.generate[i - 1]?.end ?? 0 : Math.max(0, pin!.at - pin!.in)
    const max = start
      ? range.end - 1
      : item
        ? plan.generate[i + 1]?.start ?? plan.frames
        : Math.min(plan.frames, pin!.at - pin!.in + framesIn(source!.file, fps))
    const change = (n: number) => {
      const at = Math.max(min, Math.min(max, n))
      playback.seek(start ? at : at - 1)
      if (item) {
        const generate = plan.generate.map((old) => (old === item ? { ...old, [side]: at } : old))
        return { ...plan, generate }
      }
      const from = pin!.in + at - pin!.at
      return { ...plan, source: start ? { ...pin!, at, in: from } : { ...pin!, out: from } }
    }
    return (
      <span
        className={`plan-handle ${side}`}
        role="slider"
        tabIndex={0}
        aria-label={`Trim ${item ? "edit " + (i + 1) : "source"} ${side}`}
        aria-valuenow={value}
        aria-valuemin={min}
        aria-valuemax={max}
        aria-valuetext={timecode(value, fps)}
        onPointerDown={(e) => {
          if (e.button !== 0 || !scale || gesture.current) return
          e.preventDefault()
          e.stopPropagation()
          e.currentTarget.focus()
          e.currentTarget.setPointerCapture(e.pointerId)
          if (!item) onSourceEdit()
          select(item?.id)
          gesture.current = { pointer: e.pointerId, x: e.clientX, base: plan, candidate: plan }
          playback.seek(start ? range.start : range.end - 1)
        }}
        onPointerMove={(e) => {
          const g = gesture.current
          if (!g || g.pointer !== e.pointerId || !scale || !deepEqualDraftValue(g.base, plan)) return
          g.candidate = change(range[side] + Math.round((e.clientX - g.x) / scale))
          show(g.candidate)
        }}
        onPointerUp={(e) => {
          const g = gesture.current
          if (!g || g.pointer !== e.pointerId) return
          show(undefined)
          gesture.current = null
          if (!deepEqualDraftValue(plan, g.base)) return say("The timeline changed during the drag. Review the new range.")
          if (!deepEqualDraftValue(g.candidate, plan)) commit(g.candidate)
        }}
        onLostPointerCapture={() => {
          gesture.current = null
          show(undefined)
        }}
        onKeyDown={(e) => {
          if (e.key !== "ArrowLeft" && e.key !== "ArrowRight" && e.key !== "Home" && e.key !== "End") return
          e.stopPropagation()
          e.preventDefault()
          if (!item) onSourceEdit()
          const next =
            e.key === "Home" ? min : e.key === "End" ? max : value + (e.key === "ArrowLeft" ? -1 : 1) * (e.shiftKey ? 10 : 1)
          select(item?.id)
          if (next !== value) commit(change(next))
        }}
      >
        {draft && draft === now && <b>{timecode(value, fps)}</b>}
      </span>
    )
  }

  return (
    <>
      {editRange && (
        <output className="plan-length" aria-label="Edit duration">
          {timecode(editRange.start, fps)} – {timecode(editRange.end, fps)} · {((editRange.end - editRange.start) / fps).toFixed(2)} s
        </output>
      )}
      <div className="plan-rows">
        <div className="plan-labels">
          <span>Generate</span>
          <button className="tb" type="button" onClick={() => select()}>
            Source
          </button>
        </div>
        <div ref={trackEl} className="tl-track">
          <div className="tl-rail" onPointerDown={seek}>
            {scale > 0 && fps <= 1000 && <Ruler frames={plan.frames} scale={scale} width={width} fps={fps} from={0} to={width} />}
          </div>
          <div className="plan-row" onPointerDown={seek}>
            {!now.generate.length && (
              <button
                type="button"
                className="plan-new"
                onPointerDown={(e) => e.stopPropagation()}
                onClick={() => {
                  playback.seek(0)
                  add(true)
                }}
              >
                + Edit range
              </button>
            )}
            {now.generate.map((item, i) => (
              <div
                key={item.id}
                className={`plan-span ${item.cut ? "cut" : "continuous"}${item.id === selected ? " active" : ""}`}
                style={geometry(item)}
              >
                <button
                  type="button"
                  data-start={item.start}
                  data-end={item.end}
                  title={item.prompt}
                  aria-pressed={item.id === selected}
                  aria-label={`${item.cut ? "Cut" : "Continue"} ${i + 1}, frames ${item.start} to ${item.end}`}
                  onClick={() => {
                    select(item.id)
                    playback.seek(item.start)
                  }}
                >
                  {item.prompt.trim() || (item.cut ? "New shot" : "Continue shot")}
                </button>
                {item.id === selected && (
                  <>
                    {handle(i, "start")}
                    {handle(i, "end")}
                  </>
                )}
              </div>
            ))}
          </div>
          <div
            className="plan-row"
            onPointerDown={(e) => {
              seek(e)
              select()
            }}
          >
            {sourceRange && (
              <div className={`plan-span source${selected ? "" : " active"}`} style={geometry(sourceRange)}>
                <button type="button" aria-label="Select source" onClick={() => select()}>
                  {clip && <Strip place={clip} scale={scale} />}
                  <span>{source?.name ?? "Source unavailable"}</span>
                </button>
                {!selected && (
                  <>
                    {handle(-1, "start")}
                    {handle(-1, "end")}
                  </>
                )}
              </div>
            )}
          </div>
          <Playhead playback={playback} scale={scale} />
        </div>
      </div>
    </>
  )
}

function trackPlace(plan: VideoPlan, source: SourceTake | undefined, scale: number) {
  const place = track(plan, source).placed.find((p) => p.clip.path)
  return place && { ...place, w: place.frames * scale }
}

import { type CSSProperties, type DragEvent, type KeyboardEvent, type MouseEvent, type PointerEvent as ReactPointerEvent, type ReactNode, memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from "react"
import { useConnection } from "../../app/Connection"
import { loadAssetsOpen, loadClipsHeight, saveAssetsOpen, saveClipsHeight } from "../../app/view"
import type { ClipNow, Framing } from "../../api/calcifer"
import { Icon } from "../../ui/Icon"
import { here } from "../../ui/inPlace"
import { Menu } from "../../ui/Menu"
import { percentOf } from "../../panels/format"
import { useSignal } from "../../ui/signal"
import { carriedAt, LET_GO, type LetGo } from "../carry"
import { CornerResize } from "../card/CornerResize"
import { TakesRail } from "../card/TakesRail"
import type { CanvasStore } from "../CanvasStore"
import { useCanvasStore, useElement } from "../context"
import { useGoesThere, useHasRoom } from "../FocusColumn"
import { FocusFrame } from "../FocusFrame"
import { Thumb } from "../Media"
import { readable } from "../names"
import { displayAspect, isRatio, valuesOf } from "../shown"
import { sentFieldsOf } from "../state"
import { AssetsPanel } from "./AssetsPanel"
import { isJoining } from "./exportFilm"
import { allClips, asPlanned, boxOf, broughtBack, clipAt, clipOf, clockAt, closed, coverOf, cutFields, type CutSettings, cutShape, filmAspect, filmOwed, frameAt, GONE, heldToTakes, indexAt, inSteps, isCutNow, isStill, lay, lengthOf, letGo, mention, named, ownClips, ownOf, type Placed, plannedOf, type Pulled, putInto, resized, type Row, rowsOf, sameRows, rulerLabel, sameCut, snapped, span, split, takenOut, tidied, trimmedIn, trimmedOut, without, withPlans, xOf } from "./model"
import { Monitor, pictureIn, Strip } from "./Monitor"
import { Playhead, Ruler, Transport } from "./Player"
import { useLightCopies } from "./light"
import { Preview } from "./Preview"
import { CloseInPlace } from "../RenderOnNew"
import { FilmActions } from "./FilmActions"
import { PlannedWords } from "./ShotSheet"
import "./timeline.css"

/** The place for the next clip, past the last one: an invitation, in no film. */
const SLOT = 132
/** What the line shows from left to right as it opens, whatever is on it. An empty one shows it in slots of a shot each. */
const OPEN_S = 30
const SLOT_S = 10
/** Narrower than this, a clip's handles stand outside it. */
const NARROW = 56
/** Narrower than this, a clip's name wouldn't show a few letters: it's in its tooltip. */
const NAMELESS = 44
/** A dragged clip's ends meet another one's within so many pixels, unless Shift is held. */
const SNAPS = 10
/** A pull this near the end of the line rolls it on. */
const ROLLS = 40
/** The clips part this far for what's being dragged in. */
const GAP = 64
/** Out to 20 minutes, in to a few frames. */
const LEAST_ZOOM = 1 / 40
const MOST_ZOOM = 64
/** A cut changed this long ago, and nothing since, is joined into its next version. */
const JOIN_MS = 1200
/** How high the clips are, and how far the border over them can be pulled. The film above keeps `FILM_LEAST`. */
const CLIPS = 100
const CLIPS_LEAST = 56
const CLIPS_MOST = 320
const FILM_LEAST = 180
/** The other rows are thinner than the film's own. */
const THINNER = 0.6
/** So far above the highest row or below the lowest, a clip is let go in a new one. */
const BEYOND = 6
const onResize = (listener: () => void) => {
  window.addEventListener("resize", listener)
  return () => window.removeEventListener("resize", listener)
}

/** So many frames in seconds, as short as they can be said. */
const tenths = (frames: number, fps: number) => Math.round((frames / fps) * 10) / 10
/** How long a shot that's pulled will be asked for. */
const plannedSeconds = (store: CanvasStore, { clip, frames }: Placed, fps: number) => {
  const takes = lengthOf(store, boxOf(clip))
  return takes ? inSteps(frames, fps, takes) : tenths(frames, fps)
}

/** Follows a pointer, wherever it goes, until it lets go. */
function follow(event: ReactPointerEvent, moving: (event: PointerEvent) => void, ended: () => void) {
  event.preventDefault()
  event.stopPropagation()
  const pointer = event.pointerId
  // Off the timeline the pointer is still this gesture's.
  event.currentTarget.closest(".tl")?.setPointerCapture(pointer)
  const move = (next: PointerEvent) => {
    if (next.pointerId === pointer) moving(next)
  }
  const up = (next: PointerEvent) => {
    if (next.pointerId !== pointer) return
    window.removeEventListener("pointermove", move)
    window.removeEventListener("pointerup", up)
    window.removeEventListener("pointercancel", up)
    ended()
  }
  window.addEventListener("pointermove", move)
  window.addEventListener("pointerup", up)
  window.addEventListener("pointercancel", up)
}

/** Its sound, as a waveform of the whole source under the same window as its frames. A still has none. */
function Sound({ place, scale }: { place: Placed; scale: number }) {
  const { clip } = place
  if (!clip.sha256 || isStill(clip)) return null
  return (
    <div className="tl-wave" style={{ left: -place.in * scale, width: (clip.holds ?? place.frames) * scale }}>
      <Thumb sha256={clip.sha256} cardWidth={1024} wave exact />
    </div>
  )
}

const Clip = memo(function Clip({
  place,
  row,
  scale,
  high,
  x,
  fps,
  selected,
  lifted,
  onBody,
  onHandle,
  onMenu,
}: {
  place: Placed
  row: number
  scale: number
  high: number
  x: number
  fps: number
  selected: boolean
  lifted: boolean
  onBody: (event: ReactPointerEvent, index: number, row: number) => void
  onHandle: (event: ReactPointerEvent, index: number, side: "in" | "out", row: number) => void
  onMenu: (index: number, x: number, y: number, row: number) => void
}) {
  const { clip, index } = place
  const name = clip.name ?? named(clip)
  const common = {
    "data-clip": index,
    "data-name": name,
    "data-in": place.in,
    "data-out": place.out,
    "data-frames": place.frames,
    onPointerDown: (event: ReactPointerEvent) => onBody(event, index, row),
    onContextMenu: (event: MouseEvent) => {
      event.preventDefault()
      event.stopPropagation()
      onMenu(index, event.clientX, event.clientY, row)
    },
  }
  // Too narrow for a handle at each end and something to hold it by between them: they stand outside.
  const short = place.w < NARROW ? "short" : ""
  const handles = (["in", "out"] as const).map((side) => (
    <i key={side} className={`tl-handle ${side}`} aria-label={`Pull the ${side === "in" ? "start" : "end"} of ${name}`} onPointerDown={(event) => onHandle(event, index, side, row)} />
  ))
  if (plannedOf(clip)) {
    return (
      <div className={`tl-clip planned ${short} ${selected ? "on" : ""} ${lifted ? "lifted" : ""}`} style={{ transform: `translateX(${x}px)`, width: place.w }} title={`${name} isn't made yet. The film goes on without it.`} {...common}>
        {place.w >= NAMELESS && <span className="tl-name">{readable(name)}</span>}
        <PlannedWords clip={clip} />
        {handles}
      </div>
    )
  }
  // Offline it lasts nothing, as its film goes on without it: a flag where it stands, which still says why and can still be taken out.
  if (clip.missing) {
    return (
      <div className={`tl-clip offline ${selected ? "on" : ""}`} style={{ transform: `translateX(${x}px)` }} data-missing={clip.missing} role="img" aria-label={`${name} is missing (${clip.missing})`} title={`${name} is missing (${clip.missing}). The video plays on without it.`} {...common}>
        !
      </div>
    )
  }
  return (
    <div className={`tl-clip ${short} ${selected ? "on" : ""} ${lifted ? "lifted" : ""}`} style={{ transform: `translateX(${x}px)`, width: place.w }} title={`${name} · ${clockAt(place.frames, fps)}`} {...common}>
      <div className="tl-picture">
        <Strip place={place} scale={scale} height={high} />
        {place.w >= NAMELESS && <span className="tl-name">{readable(name)}</span>}
      </div>
      <div className="tl-sound">
        <Sound place={place} scale={scale} />
      </div>
      {handles}
    </div>
  )
})

/** How a clip of another shape can lie in the Timeline's frame. */
const WAYS: [Framing, string, string][] = [
  ["fill", "Fill", "Clips of another shape fill the frame, cropped at the middle"],
  ["fit", "Fit", "Clips of another shape are shown whole, with black beside them"],
]

/** A clip's own menu: how it lies in the Timeline's frame. As the Timeline has them is no choice of its own. */
function ClipMenu({ at, clip, framing, onFraming, close }: { at: { x: number; y: number }; clip: ClipNow; framing: Framing; onFraming: (framing: Framing) => void; close: () => void }) {
  const name = clip.name ?? named(clip)
  return (
    <Menu x={at.x} y={at.y} label={`${name}'s menu`} close={close}>
      {WAYS.map(([way, label]) => {
        const now = (clip.framing ?? framing) === way
        return (
          <button key={way} type="button" role="menuitem" className="tl-framing" aria-current={now || undefined} onClick={() => { close(); if (!now) onFraming(way) }}>
            {label} {way === "fill" ? "the frame" : "in the frame"}
            {now && <Icon name="check" />}
          </button>
        )
      })}
    </Menu>
  )
}

/** Split, there when the playhead is inside a clip. */
function SplitButton({ preview, clips, fps, onSplit }: { preview: Preview; clips: ClipNow[]; fps: number; onSplit: () => void }) {
  const frame = useSignal(preview.frame)
  return (
    <button type="button" className="tb" aria-label="Split at playhead" title="Split at playhead (S)" disabled={!split(clips, fps, frame)} onClick={onSplit}>
      <Icon name="split" />
      Split
    </button>
  )
}

/**
 * The Edit in Focus, as any video editor has it (Paul, 11-12, cl-957): the cut playing full size in the frame every box has, and under it one
 * track of clips on a time ruler, each as long as it lasts, its frames and its sound, end to end or apart. Drag to reorder, pull an end to trim,
 * S splits at the playhead, Delete takes a clip out with Undo. It plays in the page with no render; a moment after the cut changes it's joined
 * here, free, into the box's next version. What it writes is `fields.timeline`; a version's `timeline` is what made it, which an edit carries on from.
 * Its tool's other fields (`settings`: its rate and size) are the film's, asked for as it's exported (`actions`: where that button is).
 */
export function VideoEditor({ name, settings, actions }: { name: string; settings?: ReactNode; actions?: HTMLElement | null }) {
  const store = useCanvasStore()
  const { client } = useConnection()
  const view = useElement(name)
  const asset = view?.asset
  const nodeIdRef = useRef(view?.id ?? store.idOf(name))
  if (view?.id) nodeIdRef.current = view.id
  const nameRef = useRef(name)
  nameRef.current = name
  const resolveName = useCallback(() => {
    if (nodeIdRef.current) return store.getById(nodeIdRef.current)?.localName
    return nameRef.current
  }, [store])
  const version = view?.ui.viewed === undefined ? undefined : asset?.prefixes?.find((held) => held.number === view.ui.viewed)
  const viewed = version?.timeline
  const written = rowsOf(viewed ?? asset?.timeline)
  const [draft, setDraft] = useState<Row[] | null>(null)
  const drafted = useRef(draft)
  drafted.current = draft
  // What the version was cut with that the draft carries on from, until the box says the same.
  const [carried, setCarried] = useState<CutSettings | null>(null)
  const from = viewed ?? (draft ? carried : null)
  const carrying = useRef({ viewed, from })
  carrying.current = { viewed, from }
  const fps = (from ?? asset?.timeline)?.fps ?? 24
  /** A shot that isn't made yet, at the length it's pulled to. */
  const [pulledTo, setPulledTo] = useState<Pulled | null>(null)
  const planned = () => (draft ?? written).map((row): Row => ({ ...row, clips: withPlans(store, row.clips, fps, pulledTo) }))
  // The lengths their boxes ask for, wherever they're changed.
  const plans = useSyncExternalStore(store.sceneRevision.subscribe, () => planned().flatMap(({ clips }) => clips.map((clip) => plannedOf(clip) || clip.missing)).join())
  // biome-ignore lint/correctness/useExhaustiveDependencies: `plans` says that a planned length changed
  const rows = useMemo(planned, [store, draft, written, fps, plans, pulledTo])
  const [leftAt] = useState(view?.ui.leftAt)
  /** The row that's worked on, the picked clip's: what's done to `clips` is done there. None: the film's own. */
  const [inHand, setInHand] = useState<number | null>(leftAt?.row ?? null)
  const main = ownOf(rows)
  const hand = inHand !== null && inHand < rows.length ? inHand : main
  const clips = rows[hand].clips
  const [selected, setSelected] = useState<number | null>(leftAt?.clip ?? null)
  const [zoom, setZoom] = useState(leftAt?.zoom ?? 1)
  const [room, setRoom] = useState(0)
  const [seen, setSeen] = useState({ from: 0, to: 0 })
  const [caret, setCaret] = useState<number | null>(null)
  /** Where what's dragged in goes, outside the film's own row: which row, and how far along (`caret` in that one). */
  const [drop, setDrop] = useState<{ into: number; x: number } | null>(null)
  const [frozen, setFrozen] = useState<number | null>(null)
  /** The clip that's dragged, and the frame it would begin at. */
  const [lift, setLift] = useState<{ from: number; to: number; hand: number; near: number; line?: number; into: number; down: number } | null>(null)
  /** The gap that's picked: the one before this clip. */
  const [pickedGap, setPickedGap] = useState<number | null>(null)
  /** The end being pulled, and why it goes no further. */
  const [trim, setTrim] = useState<{ index: number; side: "in" | "out"; stop?: string; line?: number } | null>(null)
  /** A clip was pulled past the end of its video: how long it would have been. */
  const [longer, setLonger] = useState<{ clip: string; index: number; seconds: number } | null>(null)
  const [preview] = useState(() => new Preview(client, store.projectId))
  /** What covers the film's own row, silent. That one plays on under it, with its sound. */
  const [over] = useState(() => new Preview(client, store.projectId, preview))
  const scroller = useRef<HTMLDivElement>(null)
  const track = useRef<HTMLDivElement>(null)
  const box = useRef<HTMLDivElement>(null)
  // The timeline shows its draft from a gesture's start until a read holds what that wrote.
  const mounted = useRef(true)
  useEffect(() => {
    mounted.current = true
    return () => { mounted.current = false }
  }, [])
  const gesture = useRef(false)
  const awaited = useRef<string | null>(null)
  // A clip of a file still on its way isn't in what's read yet, and one that just came isn't measured yet.
  const coming = Boolean(sentFieldsOf(view)?.timeline)
  const read = allClips(written)
  const unmeasured = draft && allClips(draft).some(({ clip, holds }, i) => holds && read[i]?.clip === clip && !read[i].holds && !read[i].missing)
  const comes = useRef(false)
  const armed = useRef<{ index: number; side: "in" | "out" } | null>(null)
  /** The clip pressed last. A press hands the pointer to the whole timeline (`follow`), so that's where a double click arrives. */
  const pressed = useRef<number | null>(null)
  const writing = useRef(false)
  const pendingWrite = useRef<Record<string, unknown> | null>(null)
  /** The step of Undo that write is part of, where it's more than the cut. */
  const pendingStep = useRef<string | undefined>(undefined)
  /** Whether a cut is still on its way to being what's read. */
  const pending = useCallback(() => Boolean(writing.current || pendingWrite.current || awaited.current), [])
  // The cut the draft was drawn from. None: a version's goes back whole.
  const drawn = useRef<{ timeline?: unknown }>({})
  const drafting = useRef(false)
  drafting.current = draft !== null
  const begin = useCallback(() => {
    if (drafting.current) return
    setCarried(null)
    const targetName = resolveName()
    drawn.current = viewed || !targetName ? {} : { timeline: store.drawnFrom(targetName, "timeline") }
  }, [resolveName, store, viewed])
  const flushWrite = useCallback(async () => {
    if (writing.current || !pendingWrite.current) return
    writing.current = true
    const fields = pendingWrite.current
    pendingWrite.current = null
    let answered: string | null = null
    try {
      const targetName = resolveName()
      if (!targetName) {
        pendingWrite.current = null
        writing.current = false
        return
      }
      const answer = await store.patchInTurn(targetName, fields, drawn.current, pendingStep.current)
      drawn.current = fields
      answered = answer.etag
      if (answer.warnings?.length) here(answer.warnings.join(" "))
    } catch (error) {
      here("Couldn't save that edit", error)
      pendingWrite.current = null
    }
    writing.current = false
    if (pendingWrite.current) {
      void flushWrite()
    } else if (mounted.current) {
      const currentEtag = nodeIdRef.current ? store.getById(nodeIdRef.current)?.asset?.etag : undefined
      comes.current = Boolean(nodeIdRef.current && sentFieldsOf(store.getById(nodeIdRef.current))?.timeline)
      if (!answered || (!comes.current && currentEtag === answered)) {
        awaited.current = null
        if (!gesture.current) setDraft(null)
      } else {
        awaited.current = answered
      }
    }
  }, [resolveName, store])

  useEffect(() => {
    if (draft !== null && !gesture.current && awaited.current && !coming && !unmeasured && (comes.current || asset?.etag === awaited.current)) {
      awaited.current = null
      comes.current = false
      setDraft(null)
    }
  }, [asset?.etag, draft, coming, unmeasured])

  // The cut as the project holds it: once that changes and settles, its files there too, it's joined into the next version. So it is
  // when a shot gets its take, here or while the Timeline was shut. Leaving joins what's waiting at once.
  const fields = asset?.fields
  const cut = JSON.stringify([fields?.timeline ?? fields?.tracks ?? null, fields?.fps ?? null, fields?.aspect_ratio ?? null, fields?.framing ?? null, fields?.resolution ?? null])
  const opened = useRef(cut)
  const owed = filmOwed(asset)
  const asked = useRef("")
  const joining = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  const waits = useRef(false)
  waits.current = coming && cut !== opened.current
  useEffect(() => {
    if (coming || (cut === opened.current && (!owed || owed === asked.current))) return
    opened.current = cut
    // Once for the same files: a film that failed isn't asked for again and again.
    if (owed) asked.current = owed
    clearTimeout(joining.current)
    joining.current = setTimeout(() => {
      joining.current = undefined
      // An empty cut has no film to make.
      const targetName = resolveName()
      if (targetName && rowsNow.current.some((row) => row.clips.some((clip) => !clip.missing)) && !isJoining(store, targetName)) store.join(targetName)
    }, JOIN_MS)
  }, [cut, owed, coming, resolveName, store])
  useEffect(
    () => () => {
      if (joining.current === undefined && !waits.current) return
      clearTimeout(joining.current)
      const targetName = resolveName()
      if (targetName && rowsNow.current.some((row) => row.clips.some((clip) => !clip.missing)) && !isJoining(store, targetName)) store.join(targetName)
    },
    [resolveName, store],
  )

  const scale = frozen ?? (Math.max(1, room) / (OPEN_S * fps)) * zoom
  /** The rows as they'd be if the hand let go now. For a row of its own there's only a line until then: the rows stay under the hand. */
  const lifted = useMemo(() => {
    if (!lift) return null
    if (lift.into === hand) {
      const next = letGo(clips, fps, lift.from, lift.to, lift.hand, lift.near)
      return { rows: rows.map((row, n) => (n === hand ? { ...row, clips: next.clips } : row)), row: hand, index: next.index }
    }
    const rest = takenOut(rows, fps, hand, lift.from)
    return rows[lift.into] ? putInto(rest, fps, lift.into, clips[lift.from], lift.to, lift.hand, lift.near) : { rows: rest, row: lift.into, index: 0 }
  }, [rows, hand, clips, fps, lift])
  const shown = lifted?.rows ?? rows
  const layouts = useMemo(() => shown.map((row) => lay(row.clips, fps, scale)), [shown, fps, scale])
  const layout = layouts[hand]
  /** The whole film, as long as its row that ends last. */
  const line = useMemo(() => ({ placed: [], frames: Math.max(...layouts.map(({ frames }) => frames)), scale, width: Math.max(...layouts.map(({ width }) => width)) }), [layouts, scale])
  // The line goes on past the last clip.
  const lineWidth = Math.max(room, line.width + SLOT + (caret === null ? 0 : GAP))
  // A new scale (a zoom) moves every clip with the ruler at once; only a reorder slides them.
  const drawnAt = useRef(scale)
  const rescaled = drawnAt.current !== scale
  drawnAt.current = scale
  const cover = useMemo(() => coverOf(layouts, main, line.frames), [layouts, main, line])
  const ownLine = useMemo(() => ({ ...layouts[main], frames: line.frames }), [layouts, main, line])
  useEffect(() => {
    preview.edit(ownLine, fps)
    over.edit(cover, fps)
  }, [preview, over, ownLine, cover, fps])
  useLightCopies(preview, ownLine)
  useLightCopies(over, cover)
  useEffect(
    () => () => {
      preview.stop()
      over.stop()
    },
    [preview, over],
  )
  // Its own frame at the playhead from the first, at its own size: not a poster stretched over the player (cl-1080).
  const framed = line.frames > 0
  useEffect(() => {
    if (framed) preview.seek(preview.frame.get() || (leftAt?.frame ?? 0))
  }, [preview, framed, leftAt])
  useEffect(() => {
    const targetName = resolveName()
    if (leftAt && targetName) store.patchUi(targetName, { leftAt: undefined })
  }, [leftAt, resolveName, store])

  const madeWith: Record<string, unknown> = from ?? valuesOf(view)
  const own = isRatio(madeWith.aspect_ratio) ? madeWith.aspect_ratio : undefined
  const shape = own ?? cutShape(ownClips(rows))
  const film = viewed && !draft ? displayAspect(version?.main) : undefined
  const aspect = film ?? filmAspect(shape, ownClips(rows), madeWith.resolution)
  const framing: Framing = madeWith.framing === "fit" ? "fit" : "fill"
  const shaped = useRef(own)
  shaped.current = own

  useLayoutEffect(() => {
    const held = scroller.current
    if (!held) return
    const measure = () => {
      setRoom(held.clientWidth)
      setSeen({ from: held.scrollLeft, to: held.scrollLeft + held.clientWidth })
    }
    measure()
    const watch = new ResizeObserver(measure)
    watch.observe(held)
    held.addEventListener("scroll", measure, { passive: true })
    return () => {
      watch.disconnect()
      held.removeEventListener("scroll", measure)
    }
  }, [])

  /** `all` is the cut from now on, made with `change` too: with all that a version was cut with, if it's one that's on the screen. */
  const save = useCallback(
    (all: Row[], change: CutSettings = {}, step?: string) => {
      if (!gesture.current) begin()
      gesture.current = false
      awaited.current = null
      const { viewed, from } = carrying.current
      // An older cut is that one again: its clips keep the takes it was cut with.
      const { rows: next, row } = tidied(viewed ? all.map((held) => ({ ...held, clips: heldToTakes(store, held.clips).clips })) : all, handNow.current)
      setInHand((handNow.current = row))
      known.current = next.length
      setDraft(next)
      const targetName = resolveName()
      const now = targetName ? valuesOf(store.get(targetName)) : {}
      pendingWrite.current = { ...pendingWrite.current, ...(viewed && broughtBack(viewed, now)), ...cutFields(rowsNow.current, next, shaped.current), ...change }
      pendingStep.current = step
      setCarried(from && { ...from, ...change })
      void flushWrite()
      // What's on the screen is what the edit is now, whichever version it carried on from.
      if (targetName) store.view(targetName)
    },
    [begin, flushWrite, resolveName, store],
  )
  // The row in hand, for what a hand does: at once, before it's drawn.
  const handNow = useRef(hand)
  handNow.current = hand
  const rowsNow = useRef(rows)
  rowsNow.current = rows
  const layoutsNow = useRef(layouts)
  layoutsNow.current = layouts
  const lineNow = useRef(line)
  lineNow.current = line
  const current = useRef(clips)
  current.current = clips
  const place = useRef(layout)
  place.current = layout
  /** Takes row `row` in hand. */
  const take = useCallback((row: number) => {
    if (row === handNow.current || !rowsNow.current[row]) return
    setInHand((handNow.current = row))
    current.current = rowsNow.current[row].clips
    place.current = layoutsNow.current[row]
  }, [])
  // Undo, or somebody else, has brought or taken a row: what was picked by its place can be another one now.
  const known = useRef<number | null>(null)
  useLayoutEffect(() => {
    const was = known.current
    if (was === null && !allClips(rows).length) return
    known.current = rows.length
    if (was === null || was === rows.length) return
    setInHand(null)
    setSelected(null)
  }, [rows])
  /** All rows, the one in hand with `clips`. */
  const swapped = useCallback((clips: ClipNow[]) => rowsNow.current.map((row, n) => (n === handNow.current ? { ...row, clips } : row)), [])
  const commit = useCallback((next: ClipNow[], change?: CutSettings, step?: string) => save(swapped(next), change, step), [save, swapped])
  const pixels = useRef(scale)
  pixels.current = scale

  // A pointer's place on the track, in its own pixels.
  const xAt = useCallback((clientX: number) => {
    const held = track.current?.getBoundingClientRect()
    return held && held.width ? ((clientX - held.left) / held.width) * track.current!.offsetWidth : 0
  }, [])

  // How it is as Focus leaves it, and there again.
  const picks = useRef(selected)
  picks.current = selected
  const zoomed = useRef(zoom)
  zoomed.current = zoom
  useEffect(() => {
    const at = () => ({ clip: picks.current, row: picks.current === null ? null : handNow.current, frame: preview.frame.get(), zoom: zoomed.current, left: scroller.current?.scrollLeft ?? 0 })
    store.timelineAt = at
    return () => {
      if (store.timelineAt === at) store.timelineAt = undefined
    }
  }, [preview, store])
  const scrolled = useRef(!leftAt)
  useLayoutEffect(() => {
    if (scrolled.current || !room || !line.frames || !scroller.current) return
    scrolled.current = true
    scroller.current.scrollLeft = leftAt?.left ?? 0
  }, [line, room, leftAt])

  /** Zoomed to `next` times how it opens, around `anchor` (a client x), else the playhead. */
  const zoomTo = useCallback(
    (next: number, anchor?: number) => {
      const held = scroller.current
      const to = Math.max(LEAST_ZOOM, Math.min(MOST_ZOOM, next))
      if (!held) return setZoom(to)
      // Around the pointer, else the playhead where it's in view, else the middle of what is.
      let at = anchor === undefined ? xOf(place.current, preview.frame.get()) : xAt(anchor)
      if (anchor === undefined && (at < held.scrollLeft || at > held.scrollLeft + held.clientWidth)) at = held.scrollLeft + held.clientWidth / 2
      const onScreen = at - held.scrollLeft
      setZoom((was) => {
        requestAnimationFrame(() => {
          held.scrollLeft = (at * to) / was - onScreen
        })
        return to
      })
    },
    [preview, xAt],
  )

  // Pinching, or Ctrl and the wheel, zooms around the pointer: down to a frame you can take hold of.
  useEffect(() => {
    const held = scroller.current
    if (!held) return
    const wheel = (event: WheelEvent) => {
      if (!event.ctrlKey && !event.metaKey) return
      event.preventDefault()
      setZoom((was) => {
        const next = Math.max(LEAST_ZOOM, Math.min(MOST_ZOOM, was * Math.exp(-event.deltaY * 0.01)))
        const at = xAt(event.clientX)
        const onScreen = at - held.scrollLeft
        requestAnimationFrame(() => {
          held.scrollLeft = (at * next) / was - onScreen
        })
        return next
      })
    }
    held.addEventListener("wheel", wheel, { passive: false })
    return () => held.removeEventListener("wheel", wheel)
  }, [xAt])

  /** The line scrolled to clip `index`, the last one with the place for the next behind it. */
  const bring = useCallback((index: number) => {
    const held = scroller.current
    const { placed } = place.current
    const to = placed[index]
    if (!held || !to) return
    const end = to.x + to.w + (index === placed.length - 1 ? SLOT : 0)
    if (to.x < held.scrollLeft) held.scrollLeft = to.x
    else if (end > held.scrollLeft + held.clientWidth) held.scrollLeft = Math.min(to.x, end - held.clientWidth)
  }, [])
  // One that's just been put there, once it's laid out.
  const bringing = useRef<number | null>(null)
  // biome-ignore lint/correctness/useExhaustiveDependencies: a new layout is what it waits for
  useLayoutEffect(() => {
    if (bringing.current === null || !room) return
    bring(bringing.current)
    bringing.current = null
  }, [layout, room, bring])
  /** The line pages along with the playhead. */
  const seePlayhead = useCallback(() => {
    const held = scroller.current
    const x = xOf(place.current, preview.frame.get())
    if (held && (x < held.scrollLeft || x > held.scrollLeft + held.clientWidth)) held.scrollLeft = x
  }, [preview])
  useEffect(() => preview.frame.subscribe(() => { if (preview.playing.get()) seePlayhead() }), [preview, seePlayhead])

  /** The clip before or behind the picked one, else the one under the playhead, with the playhead on its first frame. */
  const step = useCallback(
    (by: 1 | -1) => {
      const { placed } = place.current
      const to = placed[selected === null ? (clipAt(place.current, preview.frame.get())?.index ?? 0) : Math.max(0, Math.min(placed.length - 1, selected + by))]
      if (!to) return
      armed.current = null
      pressed.current = null
      setPickedGap(null)
      setSelected(to.index)
      preview.seek(to.at)
      bring(to.index)
    },
    [bring, preview, selected],
  )

  /** Follows a pointer with `go`, also while it's held at an end of the line, which then rolls on under it. `free`: Shift is held, so nothing snaps. */
  const rolling = useCallback((event: ReactPointerEvent, go: (clientX: number, free: boolean, clientY: number) => void, ended: () => void) => {
    let x = event.clientX
    let y = event.clientY
    let free = event.shiftKey
    let roll = 0
    const rolls = () => {
      const held = scroller.current
      if (held) {
        const seen = held.getBoundingClientRect()
        const was = held.scrollLeft
        held.scrollLeft += (x > seen.right - ROLLS ? x - seen.right + ROLLS : x < seen.left + ROLLS ? x - seen.left - ROLLS : 0) / 4
        if (held.scrollLeft !== was) go(x, free, y)
      }
      roll = requestAnimationFrame(rolls)
    }
    follow(
      event,
      (next) => {
        x = next.clientX
        y = next.clientY
        free = next.shiftKey
        roll ||= requestAnimationFrame(rolls)
        go(x, free, y)
      },
      () => {
        cancelAnimationFrame(roll)
        ended()
      },
    )
  }, [])

  const scrub = useCallback(
    (event: ReactPointerEvent) => {
      if (event.button !== 0) return
      box.current?.focus({ preventScroll: true })
      armed.current = null
      pressed.current = null
      setSelected(null)
      setPickedGap(null)
      take(ownOf(rowsNow.current))
      preview.seek(frameAt(lineNow.current, xAt(event.clientX)))
      follow(event, (next) => preview.seek(frameAt(lineNow.current, xAt(next.clientX))), () => {})
    },
    [preview, take, xAt],
  )

  /** Which row client `y` is in, by where the rows are now: -1 below them all, one more than there are above. */
  const rowsAt = useCallback(() => {
    const drawn = [...(track.current?.querySelectorAll<HTMLElement>(".tl-clips") ?? [])].map((held) => ({ row: Number(held.dataset.row), ...held.getBoundingClientRect().toJSON() as DOMRect }))
    return (y: number) => {
      const [highest, lowest] = [drawn[0], drawn.at(-1)]
      if (!highest || !lowest) return 0
      if (y < highest.top - BEYOND) return drawn.length
      if (y > lowest.bottom + BEYOND) return -1
      return (drawn.find((held) => y <= held.bottom) ?? lowest).row
    }
  }, [])

  const onBody = useCallback(
    (event: ReactPointerEvent, index: number, row: number) => {
      if (event.button !== 0) return
      box.current?.focus({ preventScroll: true })
      armed.current = null
      take(row)
      setSelected(index)
      setPickedGap(null)
      pressed.current = index
      const from = xAt(event.clientX)
      const held = place.current.placed[index]
      const down = frameAt(lineNow.current, from)
      const rowAt = rowsAt()
      const others = layoutsNow.current.flatMap(({ placed }, n) => (n === row ? [] : placed.flatMap(({ at, frames }) => [at, at + frames])))
      const beside = place.current.placed.flatMap(({ at, frames }, n) => (n === index ? [] : [at, at + frames]))
      const top = event.currentTarget.getBoundingClientRect().top - (track.current?.getBoundingClientRect().top ?? 0) - event.clientY
      let to: number | null = null
      let near = 0
      let hand = 0
      let into = row
      setFrozen(pixels.current)
      rolling(
        event,
        (clientX, free, clientY) => {
          const x = xAt(clientX)
          into = rowAt(clientY)
          if (to === null && Math.abs(x - from) < 4 && into === row) return
          near = free ? 0 : SNAPS / pixels.current
          hand = Math.round(x / pixels.current)
          const wants = Math.round((x - from) / pixels.current) + held.at
          const { at, line } = into === row ? snapped(current.current, fps, index, wants, preview.frame.get(), near, others) : snapped([held.clip], fps, 0, wants, preview.frame.get(), near, [...others, ...beside])
          to = at
          setLift({ from: index, to, hand, near, line: free ? undefined : line, into, down: top + clientY })
        },
        () => {
          setFrozen(null)
          setLift(null)
          if (to === null) return preview.seek(down)
          if (into === row) {
            const next = letGo(current.current, fps, index, to, hand, near)
            if (!sameCut(next.clips, current.current)) commit(next.clips)
            return setSelected(next.index)
          }
          const next = putInto(takenOut(rowsNow.current, fps, row, index), fps, into, held.clip, to, hand, near)
          // The only one of the highest row, pulled above that, is where it was.
          if (sameRows(next.rows, rowsNow.current)) return
          handNow.current = next.row
          save(next.rows)
          setSelected(next.index)
        },
      )
    },
    [commit, fps, preview, rolling, rowsAt, save, take, xAt],
  )

  /** The clip at `index` as `change`, an end of it pulled, the picture on the frame it's cut on. */
  const pull = useCallback(
    (clips: ClipNow[], index: number, side: "in" | "out", change: ClipNow, inHand = false): ClipNow[] => {
      const next = resized(clips, fps, index, side, change, inHand)
      const all = swapped(next).map((row) => lay(row.clips, fps, 1))
      const frames = Math.max(...all.map((row) => row.frames))
      const held = all[handNow.current].placed[index]
      const own = ownOf(rowsNow.current)
      over.edit(coverOf(all, own, frames), fps)
      preview.edit({ ...all[own], frames }, fps, side === "in" ? held.at : held.at + held.frames - 1)
      return next
    },
    [fps, over, preview, swapped],
  )
  const trimmed = useCallback((clip: ClipNow, side: "in" | "out", by: number) => (side === "in" ? trimmedIn(clip, fps, by) : trimmedOut(clip, fps, by)), [fps])

  /** The shot at `index`, not made yet, is to be `seconds` long. Its box says it, and with the clips that make room it's one step of this
   *  Timeline's Undo. */
  const stretch = useCallback(
    (clips: ClipNow[], index: number, side: "in" | "out", field: string, seconds: number) => {
      const film = resolveName()
      const shot = boxOf(clips[index])
      const edit = film && store.stepOn(film, [shot], `Made ${shot} ${seconds} s long`)
      const next = resized(clips, fps, index, side, asPlanned(clips[index], Math.round(seconds * fps)))
      if (!sameCut(next, clips)) commit(next, {}, edit)
      void store.setField(shot, field, seconds, edit)
    },
    [commit, fps, resolveName, store],
  )

  const onHandle = useCallback(
    (event: ReactPointerEvent, index: number, side: "in" | "out", row: number) => {
      if (event.button !== 0) return
      box.current?.focus({ preventScroll: true })
      take(row)
      setSelected(index)
      setLonger(null)
      armed.current = { index, side }
      pressed.current = null
      const from = xAt(event.clientX)
      const before = current.current
      const was = drafted.current
      const { clip, at, gap, frames } = place.current.placed[index]
      const beyond = place.current.placed.at(index + 1)
      const frozenScale = pixels.current
      const planned = plannedOf(clip)
      const shot = boxOf(clip)
      const takes = lengthOf(store, shot)
      setFrozen(frozenScale)
      setTrim({ index, side })
      setPickedGap(null)
      const playhead = preview.frame.get()
      const others = layoutsNow.current.flatMap(({ placed }, n) => (n === row ? [] : placed.flatMap(({ at, frames }) => [at, at + frames])))
      if (planned) preview.seek(at)
      begin()
      gesture.current = true
      let x = event.clientX
      let loose = event.shiftKey
      let latest: ClipNow | null = null
      let seconds: number | undefined
      /** How far past the end of its video it's pulled, in frames. */
      let past = 0
      const go = () => {
        let by = Math.round((xAt(x) - from) / frozenScale)
        let stop: string | undefined
        let line: number | undefined
        if (planned) {
          if (!takes) stop = "Its model chooses its length"
          else {
            const wants = planned + (side === "in" ? -by : by)
            const long = Math.round(Math.max(takes.min * fps, Math.min(takes.max * fps, wants)))
            seconds = inSteps(long, fps, takes)
            if (wants < long) stop = `${takes.min} s is the shortest its model makes`
            if (wants > long) stop = `${takes.max} s is the longest its model makes`
            setPulledTo({ shot, frames: long })
            setDraft(swapped(resized(before, fps, index, side, asPlanned(clip, long), true)))
          }
        } else {
          // It meets the clip across a gap, the playhead, or a clip's end in another row.
          const end = side === "in" ? at : at + frames
          const across = side === "in" ? at - gap : (beyond?.at ?? end)
          const off = (frame: number) => Math.abs(frame - end - by)
          const meets = [playhead, across, ...others].filter((frame) => frame !== end && off(frame) <= SNAPS / frozenScale).sort((a, b) => off(a) - off(b))[0]
          if (!loose && meets !== undefined) by = meets - end
          latest = trimmed(clip, side, by)
          const drawn = pull(before, index, side, latest, true)
          setDraft(swapped(drawn))
          const cut = lay(drawn, fps, 1).placed[index]
          if (!loose && meets === (side === "in" ? cut.at : cut.at + cut.frames)) line = meets
          const held = span(clip, fps)
          past = side === "out" && !isStill(clip) && clip.holds ? held.out + by - clip.holds : 0
          if (past > 0) stop = `This clip is ${tenths(clip.holds!, fps)} s long`
          else if (side === "in" && !isStill(clip) && held.in + by < 0) stop = "This clip begins here"
        }
        setTrim({ index, side, stop, line })
      }
      rolling(
        event,
        (clientX, free) => {
          x = clientX
          loose = free
          go()
        },
        () => {
          setFrozen(null)
          setTrim(null)
          setPulledTo(null)
          if (planned && takes && seconds !== undefined && Math.round(seconds * fps) !== planned) {
            setDraft(pending() ? was : null)
            gesture.current = false
            return stretch(before, index, side, takes.field, seconds)
          }
          // Pulled back to where it was, or against its end all along, it's no step for Undo.
          const next = latest && pull(before, index, side, latest)
          if (next && !sameCut(next, before)) commit(next)
          // The one before it stays only while it's still being saved: that clears it.
          else setDraft(pending() ? was : null)
          gesture.current = false
          if (past > 0 && takes && clip.holds) {
            const wanted = inSteps(clip.holds + past, fps, takes)
            if (wanted * fps > clip.holds) setLonger({ clip: clip.clip, index, seconds: wanted })
          }
        },
      )
    },
    [begin, commit, fps, pending, preview, pull, rolling, store, stretch, swapped, take, trimmed, xAt],
  )

  /** Out of the cut. */
  const remove = useCallback(
    (index: number) => {
      const before = current.current
      if (!before[index]) return
      setSelected(null)
      armed.current = null
      commit(without(before, fps, index))
      // With nothing picked, it's the film's own row again.
      setInHand(null)
    },
    [commit, fps],
  )

  /** Picks the gap before clip `index`, with the playhead at `frame` in it. */
  const pickGap = (index: number, frame: number) => {
    armed.current = null
    pressed.current = null
    setSelected(null)
    take(ownOf(rowsNow.current))
    setPickedGap(index)
    preview.seek(frame)
  }

  /** The gap before clip `index` closed: that one and those behind it move up. */
  const closeGap = useCallback(
    (index: number) => {
      setPickedGap(null)
      // Its button goes with it: the keys stay the timeline's.
      box.current?.focus({ preventScroll: true })
      commit(closed(current.current, fps, index))
    },
    [commit, fps],
  )

  /** The clip under the playhead in two, there: the second piece is selected. */
  const cutHere = useCallback(() => {
    const done = split(current.current, fps, preview.frame.get())
    if (!done) return
    armed.current = null
    commit(done.clips)
    setSelected(done.index)
  }, [commit, fps, preview])

  /** Names put in at the place `x` (a client x) falls among the clips. */
  const putIn = useCallback(
    (names: string[], x: number, y: number) => {
      setCaret(null)
      setDrop(null)
      const selfName = resolveName()
      const asked = names.filter((held) => held !== selfName)
      const taken = asked.flatMap((held) => clipOf(store, held, fps) ?? [])
      const refused = asked.filter((held) => !clipOf(store, held, fps))
      if (refused.length) here(`Only videos and images can go on the timeline, so ${refused.join(", ")} ${refused.length === 1 ? "wasn't" : "weren't"} added`)
      if (!taken.length) return
      box.current?.focus({ preventScroll: true })
      const own = ownOf(rowsNow.current)
      const into = rowsAt()(y)
      if (into === own || !allClips(rowsNow.current).length) {
        take(own)
        const at = indexAt(place.current, xAt(x))
        commit([...current.current.slice(0, at), ...taken, ...current.current.slice(at)])
        return setSelected(at)
      }
      let next = { rows: rowsNow.current, row: into, index: 0 }
      let at = Math.max(0, Math.round(xAt(x) / pixels.current))
      for (const clip of taken) {
        next = putInto(next.rows, fps, next.row, clip, at)
        const { at: begins, frames } = lay(next.rows[next.row].clips, fps, 1).placed[next.index]
        at = begins + frames
      }
      handNow.current = next.row
      save(next.rows)
      setSelected(next.index)
    },
    [commit, fps, resolveName, rowsAt, save, store, take, xAt],
  )

  const open = useCallback(
    (index: number) => {
      const targetName = resolveName()
      const clip = current.current[index]
      if (targetName && clip && store.get(boxOf(clip))) store.ports.openHere(boxOf(clip))
    },
    [resolveName, store],
  )

  /** `clip` behind the selected one, else at the end. */
  const putBehind = useCallback(
    (clip: ClipNow, after: number | null) => {
      if (after === null) take(ownOf(rowsNow.current))
      const now = current.current
      const at = after === null || !now[after] ? now.length : after + 1
      bringing.current = at
      commit([...now.slice(0, at), clip, ...now.slice(at)])
      setSelected(at)
    },
    [commit, take],
  )
  const addShot = useCallback(
    (after: number | null, seconds?: number) => {
      const targetName = resolveName()
      const shot = targetName && store.addShot(targetName, seconds)
      box.current?.focus({ preventScroll: true })
      if (shot) putBehind(clipOf(store, shot, fps) ?? { clip: mention(shot), name: shot }, after)
    },
    [fps, putBehind, resolveName, store],
  )
  const addHeld = useCallback(
    (held: string, pointed: boolean) => {
      const clip = clipOf(store, held, fps)
      if (!clip) return
      // After a click the keys are the clip's. Who goes through the assets by keys stays there.
      if (pointed) box.current?.focus({ preventScroll: true })
      putBehind(clip, selected)
    },
    [fps, putBehind, selected, store],
  )
  const [assetsOpen, setAssetsOpen] = useState(() => !read.length || loadAssetsOpen())
  const toggleAssets = () => {
    saveAssetsOpen(!assetsOpen)
    setAssetsOpen(!assetsOpen)
  }
  const assetsRoom = useHasRoom(assetsOpen)
  const [kept, setClipsHeight] = useState(() => loadClipsHeight())
  // In a low window what somebody has pulled takes no more than this of it.
  const most = useSyncExternalStore(onResize, () => Math.max(CLIPS_LEAST, Math.round(innerHeight * 0.4)))
  const clipsHeight = kept === undefined ? CLIPS : Math.min(kept, most)
  const [back, setBack] = useState(0)
  useGoesThere(box, back, true)
  /** Follows a pull, by how much higher the clips get: as far as the film above has room. */
  const clipsPulled = () => {
    const [from, film] = [clipsHeight, box.current?.parentElement?.querySelector(".focus-viewer")?.clientHeight ?? 0]
    const all = 1 + (rows.length - 1) * THINNER
    const highest = Math.max(from, Math.min(CLIPS_MOST, most, from + (film - FILM_LEAST) / all))
    return (by: number) => {
      const next = Math.round(Math.max(CLIPS_LEAST, Math.min(highest, from + by / all)))
      setClipsHeight(next)
      saveClipsHeight(next)
    }
  }
  const pullClips = (event: ReactPointerEvent<HTMLElement>) => {
    if (event.button !== 0) return
    event.stopPropagation()
    const [handle, y, to] = [event.currentTarget, event.clientY, clipsPulled()]
    handle.setPointerCapture(event.pointerId)
    handle.onpointermove = (moved) => to(y - moved.clientY)
    handle.onpointerup = handle.onpointercancel = () => {
      handle.onpointermove = handle.onpointerup = handle.onpointercancel = null
    }
  }
  const pulls = Boolean(lift || trim)
  useEffect(() => (pulls ? store.holdStill() : undefined), [store, pulls])
  const assets = useRef<HTMLElement>(null)

  const setFraming = (way: Framing | null) => (from ? save(rows, { framing: way }) : void store.setField(name, "framing", way))
  const [menu, setMenu] = useState<{ index: number; of: string; x: number; y: number } | null>(null)
  const openMenu = useCallback((index: number, x: number, y: number, row = handNow.current) => {
    take(row)
    setSelected(index)
    setMenu({ index, of: current.current[index].clip, x, y })
  }, [take])
  // The clips can change under it: it stays that clip's.
  const menuAt = !menu ? -1 : clips[menu.index]?.clip === menu.of ? menu.index : clips.findIndex((clip) => clip.clip === menu.of)
  const closeMenu = useCallback(() => setMenu(null), [])

  useEffect(() => {
    const held = box.current
    if (!held) return
    // Carried in from Files, as a box from the canvas is.
    const heard = (event: Event) => {
      const { load, x, y } = (event as LetGo).detail
      if (!load.name) return
      event.stopPropagation()
      putIn([load.name], x, y)
    }
    held.addEventListener(LET_GO, heard)
    const over = carriedAt.subscribe(() => {
      const at = carriedAt.get()
      const rect = held.getBoundingClientRect()
      const inside = at && at.x >= rect.left && at.x <= rect.right && at.y >= rect.top && at.y <= rect.bottom
      const own = ownOf(rowsNow.current)
      const into = inside && allClips(rowsNow.current).length ? rowsAt()(at.y) : own
      setCaret(inside && into === own ? indexAt(layoutsNow.current[own], xAt(at.x)) : null)
      setDrop(inside && into !== own ? { into, x: xAt(at.x) } : null)
    })
    return () => {
      over()
      held.removeEventListener(LET_GO, heard)
    }
  }, [putIn, rowsAt, xAt])
  // Files from the computer: each a box of its own on the canvas, and a clip where they were let go.
  const putFiles = (given: Iterable<File>, at: number) => {
    const files = [...given].filter((file) => /^(video|image)\//.test(file.type))
    if (!files.length) return void here("Only videos and images can go on the timeline")
    store.ports.placeFiles(files, {
      placed: (names) => {
        take(ownOf(rowsNow.current))
        const now = current.current
        commit([...now.slice(0, at), ...names.flatMap((name) => clipOf(store, name, fps) ?? []), ...now.slice(at)])
      },
    }, resolveName())
  }
  const dropFiles = (event: DragEvent) => {
    if (!event.dataTransfer.types.includes("Files")) return
    event.preventDefault()
    setCaret(null)
    putFiles(event.dataTransfer.files, indexAt(layoutsNow.current[ownOf(rowsNow.current)], xAt(event.clientX)))
  }

  const key = (event: KeyboardEvent) => {
    if ((event.target as Element).closest("input, .tl-shape, .tl-sheet, .tl-older")) return
    const held = () => {
      event.preventDefault()
      event.stopPropagation()
    }
    const letter = event.key.toLowerCase()
    const command = event.metaKey || event.ctrlKey
    if (event.key === " ") {
      held()
      preview.toggle()
    } else if ((event.key === "ArrowLeft" || event.key === "ArrowRight") && !event.altKey && !event.metaKey) {
      held()
      const by = event.key === "ArrowLeft" ? -1 : 1
      // The end just pulled, a frame at a time. Otherwise the playhead.
      if (armed.current && clips[armed.current.index]) {
        const { index, side } = armed.current
        const planned = plannedOf(clips[index])
        const shot = boxOf(clips[index])
        const takes = lengthOf(store, shot)
        setTrim({ index, side })
        if (!planned) {
          const next = pull(clips, index, side, trimmed(clips[index], side, by))
          if (!sameCut(next, clips)) commit(next)
        } else if (takes) {
          const seconds = inSteps(planned + by * (side === "in" ? -1 : 1) * takes.step * fps, fps, takes)
          if (Math.round(seconds * fps) !== planned) stretch(clips, index, side, takes.field, seconds)
        }
      } else {
        preview.seek(preview.frame.get() + by)
        seePlayhead()
      }
    } else if ((event.key === "ArrowUp" || event.key === "ArrowDown") && !command) {
      held()
      step(event.key === "ArrowUp" ? -1 : 1)
    } else if (event.key === "Enter" && !command && selected !== null && (event.target as Element).closest("button") === null) {
      held()
      open(selected)
    } else if (letter === "s" && !command) {
      held()
      cutHere()
    } else if ((event.key === "Delete" || event.key === "Backspace") && !command) {
      held()
      if (gapNow) closeGap(gapNow.index)
      else if (selected !== null && clips[selected]) remove(selected)
    } else if ((event.key === "ContextMenu" || (event.key === "F10" && event.shiftKey)) && selected !== null && clips[selected]) {
      held()
      const at = track.current?.querySelector(`[data-clip="${selected}"]`)?.getBoundingClientRect()
      if (at) openMenu(selected, Math.max(at.left, box.current?.getBoundingClientRect().left ?? 0) + 8, at.top + 8)
    } else if (!command && (event.key === "=" || event.key === "+")) {
      held()
      zoomTo(zoom * 1.5)
    } else if (!command && (event.key === "-" || event.key === "_")) {
      held()
      zoomTo(zoom / 1.5)
    }
  }

  const keyInAssets = (event: KeyboardEvent) => {
    if ((event.key === "Delete" || event.key === "Backspace") && !(event.target as Element).closest("input")) key(event)
  }

  // Looked at, and not the Timeline as it is now.
  const older = Boolean(viewed && !draft && !isCutNow(viewed, asset))
  const { gone, since } = heldToTakes(store, older ? allClips(rows) : [])
  const show = (shot: string) => {
    const row = [main, ...layouts.keys()].find((n) => layouts[n].placed.some((held) => boxOf(held.clip) === shot))
    if (row === undefined) return
    const at = layouts[row].placed.find((held) => boxOf(held.clip) === shot)!
    take(row)
    setSelected(at.index)
    preview.seek(at.at)
    bring(at.index)
  }
  const [playAt, setPlayAt] = useState<HTMLElement | null>(null)
  const picked = selected === null ? undefined : clips[selected]
  const pickedSaid = picked && readable(picked.name ?? named(picked))
  const pickedBox = picked ? boxOf(picked) : null
  // The assistant is told of it with what's written to it.
  useEffect(() => {
    store.clipPicked.set(pickedBox)
    return () => store.clipPicked.set(null)
  }, [store, pickedBox])
  const lost = picked?.missing && !plannedOf(picked) ? (picked.missing === GONE ? `${pickedSaid} isn't in the project any more` : `${pickedSaid} is missing (${picked.missing})`) : ""
  const landing = lifted ? layouts[lifted.row]?.placed[lifted.index] : undefined
  /** It's over another row, or where a new one would be: it goes with the hand then. */
  const floats = lift && lift.into !== hand ? lay([{ ...clips[lift.from], at: undefined }], fps, scale).placed[0] : undefined
  /** The new row it would get, let go now. */
  const fresh = [lift?.into, drop?.into].find((into) => into !== undefined && !layouts[into])
  const thin = Math.round(clipsHeight * THINNER)
  const high = (row: number) => (row === main ? clipsHeight : thin)
  const pulled = trim ? layout.placed[trim.index] : undefined
  const gapNow = pickedGap !== null && layout.placed[pickedGap]?.gap ? layout.placed[pickedGap] : undefined
  const pulledSays = pulled && trim && (trim.stop ?? (plannedOf(pulled.clip) ? `${plannedSeconds(store, pulled, fps)} s` : `${rulerLabel(trim.side === "in" ? pulled.in : pulled.out, fps)} · ${tenths(pulled.frames, fps)} s long`))
  const longerAt = longer && clips[longer.index]?.clip === longer.clip ? layout.placed[longer.index] : undefined
  return (
    <>
      {asset && actions && <FilmActions name={name} asset={asset} clips={allClips(rows)} film={older && version?.main ? version : undefined} settled={!draft && !Object.keys(sentFieldsOf(view) ?? {}).length} settings={settings} slot={actions} onShow={show} />}
      <AssetsPanel name={name} clips={allClips(rows)} cuts={view && asset && (asset.prefixes ?? []).filter((held) => held.main).length > 1 ? <TakesRail view={view} name={name} width={160} /> : undefined} open={assetsOpen} room={assetsRoom} toggle={toggleAssets} panel={assets} onKeyDown={keyInAssets} onAdd={addHeld} onNewShot={() => addShot(selected, SLOT_S)} />
      <FocusFrame aspect={aspect} zooms={false} side={`${assetsRoom} ${back}`} under={<Transport playback={preview} frames={line.frames} fps={fps} said={clockAt} />} underIn={playAt}>
        <div className="tl-player" style={{ aspectRatio: aspect }} tabIndex={-1} onKeyDown={key}>
          <Monitor preview={preview} layout={ownLine} empty={!line.width && !allClips(rows).length} framing={framing} aspect={aspect} />
          {cover.placed.length > 0 && <Monitor preview={over} layout={cover} covers framing={framing} aspect={aspect} />}
          {view && (
            <div className="tl-shape">
              <span className="segments" role="radiogroup" aria-label="Clips of another shape">
                {WAYS.map(([way, label, does]) => (
                  <button key={way} type="button" role="radio" aria-checked={way === framing} title={does} className={`seg canvas-control ${way === framing ? "on" : ""}`} onClick={() => way !== framing && setFraming(way === "fill" ? null : way)}>
                    {label}
                  </button>
                ))}
              </span>
              <CornerResize name={name} view={view} width={room} shape={shape} onShape={from ? (to) => save(rows, { aspect_ratio: to }) : undefined} />
            </div>
          )}
          {older && version && (
            <div className="tl-older canvas-control">
              <span>Cut {version.number}</span>
              {gone.length > 0 && <span className="tl-lost">{gone.length > 2 ? `${gone.length} clips` : gone.join(" and ")} will look different: the take or size it had is gone or no longer picked</span>}
              {since.length > 0 && <span className="tl-lost">{since.length > 2 ? `${since.length} shots` : since.join(" and ")} will be in it: made since then</span>}
              <button type="button" className="tb" title="The timeline is cut like this again" onClick={() => save(rows)}>
                Make it the film
              </button>
              <button type="button" className="tb" onClick={() => store.view(name)}>
                Back
              </button>
            </div>
          )}
          {asset?.rendering != null && (
            <div className="tl-joining" role="progressbar" aria-label="Putting the video together" aria-valuenow={percentOf(asset.rendering)}>
              <i style={{ transform: `translateX(${percentOf(asset.rendering) - 100}%)` }} />
            </div>
          )}
        </div>
      </FocusFrame>
      <div
        className="tl-pull canvas-control"
        role="separator"
        aria-orientation="horizontal"
        aria-label="Height of the clips"
        aria-valuenow={clipsHeight}
        aria-valuemin={CLIPS_LEAST}
        aria-valuemax={CLIPS_MOST}
        tabIndex={0}
        title="Pull it to make the film larger or smaller. A double-click puts it back."
        onPointerDown={pullClips}
        onDoubleClick={(event) => {
          event.stopPropagation()
          setClipsHeight(undefined)
          saveClipsHeight(undefined)
          setBack(back + 1)
        }}
        onKeyDown={(event) => {
          if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return
          event.preventDefault()
          event.stopPropagation()
          clipsPulled()(event.key === "ArrowUp" ? 8 : -8)
        }}
      />
      <div ref={box} className="tl canvas-control" style={{ "--tl-clips": `${clipsHeight}px` } as CSSProperties} tabIndex={0} aria-label="Timeline" aria-description="Up and Down pick a clip, Enter opens it" onKeyDown={key} onDoubleClick={(event) => event.target === event.currentTarget && pressed.current !== null && open(pressed.current)} onKeyUp={() => setTrim(null)} onDragOver={(event) => event.dataTransfer.types.includes("Files") && event.preventDefault()} onDrop={dropFiles}>
        <div className="tl-bar" role="toolbar" aria-label="Timeline tools">
          <div className="tl-picked">
            <span role="status" className={lost ? "tl-lost" : "tl-picked-name"} title={lost || (picked && (picked.name ?? named(picked))) || undefined}>
              {lost || (gapNow ? `Gap, ${tenths(gapNow.gap, fps)} s` : pickedSaid)}
            </span>
            {gapNow && (
              <button type="button" className="tb" title="What follows moves up (Delete)" onClick={() => closeGap(gapNow.index)}>
                Close gap
              </button>
            )}
            {picked && selected !== null && (
              <>
                <button type="button" className="tb" title="Opens this clip's box (Enter, or double-click the clip)" disabled={!store.get(boxOf(picked))} onClick={() => open(selected)}>
                  Open
                </button>
                <SplitButton preview={preview} clips={clips} fps={fps} onSplit={cutHere} />
                <button
                  type="button"
                  className="tb"
                  aria-label="Delete clip"
                  title="Delete clip (Delete)"
                  onClick={() => {
                    box.current?.focus({ preventScroll: true })
                    remove(selected)
                  }}
                >
                  <Icon name="trash" />
                </button>
              </>
            )}
          </div>
          <div ref={setPlayAt} className="tl-play" />
          <div className="tl-zooms">
            <button type="button" className="tb tl-zoom-step" aria-label="Zoom out timeline" title="Zoom out (−)" disabled={zoom <= LEAST_ZOOM} onClick={() => zoomTo(zoom / 1.5)}>
              <Icon name="minus" />
            </button>
            <button type="button" className="tb tl-zoom-step" aria-label="Zoom in timeline" title="Zoom in (+)" disabled={zoom >= MOST_ZOOM} onClick={() => zoomTo(zoom * 1.5)}>
              <Icon name="plus" />
            </button>
          </div>
        </div>
        <div ref={scroller} className="tl-scroll">
          <div ref={track} className="tl-track" style={{ width: lineWidth }}>
            <div className="tl-rail" onPointerDown={scrub}>
              <Ruler frames={Math.ceil(lineWidth / scale)} scale={scale} width={lineWidth} fps={fps} from={seen.from} to={seen.to} />
            </div>
            {[...layouts.keys()].reverse().map((row) => (
              <div key={row - main} data-row={row} className={`tl-clips ${row === main ? "" : "thin"} ${trim || rescaled ? "pulling" : ""}`} style={row === main ? undefined : ({ "--tl-clips": `${thin}px` } as CSSProperties)} aria-label={row === main ? undefined : row > main ? "A row over the film" : "A row under the film"} role={row === main ? undefined : "group"} onPointerDown={scrub}>
                {layouts[row].placed.map((held) => {
                  const lies = lifted?.row === row && lifted.index === held.index
                  if (lies && floats) return null
                  return (
                    <Clip
                      key={`${named(held.clip)}#${shown[row].clips.slice(0, held.index).filter((other) => other.clip === held.clip.clip).length}`}
                      place={held}
                      row={row}
                      scale={scale}
                      high={row === main ? pictureIn(clipsHeight) : thin}
                      fps={fps}
                      x={lies ? lift!.to * scale : held.x + (row === main && caret !== null && held.index >= caret ? GAP : 0)}
                      selected={lifted ? lies : hand === row && selected === held.index}
                      lifted={lies}
                      onBody={onBody}
                      onHandle={onHandle}
                      onMenu={openMenu}
                    />
                  )
                })}
                {/* Where it comes to lie, while the hand holds it elsewhere. */}
                {lift && lifted?.row === row && landing && (floats || Math.abs(landing.at - lift.to) > 1) && <i className="tl-lands" style={{ transform: `translateX(${landing.x}px)`, width: landing.w }} />}
                {row === main && !lift && layouts[row].placed.map((held) => held.gap > 0 && (
                  <button
                    key={`gap ${held.index}`}
                    type="button"
                    className="tl-gap"
                    aria-pressed={hand === row && pickedGap === held.index}
                    aria-label={`Gap of ${tenths(held.gap, fps)} s before ${held.clip.name ?? named(held.clip)}`}
                    title="Nothing plays here. Pick it and press Delete to close it"
                    style={{ transform: `translateX(${held.x - held.gap * scale}px)`, width: held.gap * scale }}
                    onPointerDown={(event) => {
                      if (event.button !== 0) return
                      event.stopPropagation()
                      pickGap(held.index, frameAt(line, xAt(event.clientX)))
                      box.current?.focus({ preventScroll: true })
                      event.preventDefault()
                    }}
                    // By the keys: a pointer has picked it already.
                    onClick={(event) => event.detail === 0 && pickGap(held.index, held.at - held.gap)}
                  />
                ))}
                {row === main && (allClips(rows).length ? [layouts[row].width + (caret !== null ? GAP : 0)] : Array.from({ length: OPEN_S / SLOT_S }, (_, n) => n * SLOT_S * fps * scale)).map((x) => (
                  <button
                    key={x}
                    type="button"
                    className="tl-slot"
                    aria-label="Add a shot"
                    title="New shot"
                    style={{ transform: `translateX(${x + 3}px)`, width: (allClips(rows).length ? SLOT : SLOT_S * fps * scale) - 6 }}
                    onPointerDown={(event) => event.stopPropagation()}
                    onClick={() => addShot(null, SLOT_S)}
                  >
                    <Icon name="plus" />
                  </button>
                ))}
                {row === main && caret !== null && <i className="tl-caret" style={{ transform: `translateX(${caret < layouts[row].placed.length ? layouts[row].placed[caret].x : layouts[row].width}px)` }} />}
                {drop?.into === row && <i className="tl-caret there" style={{ transform: `translateX(${drop.x}px)` }} />}
                {/* A row of its own, above them all or below. */}
                {fresh !== undefined && row === (fresh < 0 ? 0 : layouts.length - 1) && <i className={`tl-new-row ${fresh < 0 ? "under" : ""}`} />}
              </div>
            ))}
            {(lift ?? trim)?.line !== undefined && <i className="tl-snap" style={{ transform: `translateX(${(lift ?? trim)!.line! * scale}px)` }} />}
            {lift && floats && (
              <div className={`tl-floats ${hand === main ? "" : "thin"}`} style={{ "--tl-clips": `${high(hand)}px`, transform: `translateY(${Math.max(0, lift.down)}px)` } as CSSProperties}>
                <Clip place={floats} row={hand} scale={scale} high={hand === main ? pictureIn(clipsHeight) : thin} fps={fps} x={lift.to * scale} selected lifted onBody={onBody} onHandle={onHandle} onMenu={openMenu} />
              </div>
            )}
            {pulled && trim && (
              <span className={`tl-bubble ${trim.stop ? "no-further" : ""}`} style={{ transform: `translateX(${Math.max(90, pulled.x + (trim.side === "in" ? 0 : pulled.w))}px) translateX(-50%)` }}>
                {pulledSays}
              </span>
            )}
            {longer && longerAt && (
              <div className="tl-longer canvas-control" style={{ transform: `translateX(${longerAt.x + longerAt.w + 8}px)` }} role="note" onPointerDown={(event) => event.stopPropagation()}>
                <span>{boxOf(longerAt.clip)} is {tenths(longerAt.clip.holds ?? 0, fps)} s long.</span>
                <button
                  type="button"
                  className="tb"
                  title="Opens its box on a new take of that length, to be rendered there"
                  onClick={() => {
                    const shot = boxOf(longerAt.clip)
                    const takes = lengthOf(store, shot)
                    setLonger(null)
                    open(longerAt.index)
                    if (takes) void store.newDraftTake(shot).then((draft) => draft && store.setField(shot, takes.field, longer.seconds))
                  }}
                >
                  Make a take of {longer.seconds} s
                </button>
                <CloseInPlace onClose={() => setLonger(null)} />
              </div>
            )}
            {line.frames > 0 && <Playhead playback={preview} scale={scale} />}
          </div>
        </div>
      </div>
      {menu && clips[menuAt] && (
        <ClipMenu
          at={menu}
          clip={clips[menuAt]}
          framing={framing}
          close={closeMenu}
          onFraming={(way) => commit(current.current.map((clip, n) => (n === menuAt ? { ...clip, framing: way === framing ? undefined : way } : clip)))}
        />
      )}
    </>
  )
}

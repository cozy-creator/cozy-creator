import {
  type CSSProperties,
  type DragEvent,
  type KeyboardEvent,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
  type WheelEvent,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react"
import { useConnection } from "../../app/Connection"
import type { ClipNow, ShotFilm } from "../../api/calcifer"
import { Icon } from "../../ui/Icon"
import { say } from "../../ui/notes"
import { useSignal } from "../../ui/signal"
import type { CanvasStore, NodeRecord } from "../CanvasStore"
import { LET_GO, type LetGo } from "../carry"
import { useCanvasStore } from "../context"
import { deepEqualDraftValue } from "../draftTakes"
import { FocusFrame } from "../FocusFrame"
import { useFullScreen } from "../FullScreen"
import { Thumb } from "../Media"
import { MentionText } from "../MentionText"
import type { Pasted } from "../pasted"
import { FPS, formatFramePoint, framePointToken, framesIn } from "../ranges"
import { orbitOf, shownOf, takingOf, valueIn } from "../shown"
import { isRenderAsked } from "../state"
import { mentionsIn } from "../text"
import { usePastedRanges } from "../usePastedRanges"
import { CausalGraphView } from "./CausalGraphView"
import { DependencyArcs } from "./DependencyArcs"
import { KeyframeMarkers } from "./KeyframeMarkers"
import { lay, marks, type Layout, timecode } from "./model"
import { Monitor, Strip } from "./Monitor"
import {
  DRAG_FRAME_MIME,
  PinFrameMenu,
  type ActivePinFrame,
  type DraggedTimelineFrame,
} from "./PinFrameMenu"
import { Playhead, Ruler, Transport, type Playback, type VideoPlayback } from "./Player"
import { Preview } from "./Preview"
import { ShotInspector } from "./ShotInspector"
import {
  tooLong,
  buildDependencyGraph,
  deriveArcGeometries,
  downstreamShots,
  findCycles,
  removeDependencyEdge,
  reorderClipWithSeamRepair,
  startKeyframeOf,
  toggleSeamContinuity,
  upstreamShots,
  waitingOnShots,
  wouldCreateCycle,
  type DepEdge,
} from "./timelineGraph"
import {
  addAudioTrackDrop,
  addEditSourceDrop,
  addShotAndClip,
  addShotRef,
  adjoiningSeams,
  applyTrimOnLatest,
  ARC_LANE_HEIGHT,
  audioSlicesUnder,
  canonicalPlanJson,
  clipById,
  clipsForShot,
  computeLaneLayout,
  DEFAULT_SHOT_FRAMES,
  digestOf,
  findSnapFrame,
  formatDurationClean,
  isEditShot,
  makeIndependentShot,
  MAX_DRAWN_SHOT_FRAMES,
  MIN_RECOMMENDED_SHOT_FRAMES,
  moveKeyframe,
  orphanedFilms,
  parseShotFrameRef,
  parseVideoPlan,
  pinKeyframe,
  playingFilmForShot,
  rateOf,
  razorSplitAtFrame,
  razorSplitClip,
  removeAudioTrack,
  removeClip,
  removeEditSource,
  removeKeyframe,
  removeShot,
  removeShotRef,
  replaceShotRefWithPicture,
  resolveSelectorFrame,
  RULER_HEIGHT,
  shotById,
  shotColorIndex,
  shotDisplayLabel,
  shotNameKey,
  trimClip,
  updateShotRefSelector,
  type EditSourceClip,
  type FrameSelector,
  type ShotBuildStatus,
  type ShotRef,
  type SourceTake,
  type TimelineClip,
  type VideoPlanV2,
  type VideoTrack,
} from "./videoPlan"
import { FIELD, isVideoTimelineNode } from "./opens"
import { videoButton } from "./renderButtons"
import "./VideoTimeline.css"

const MAX_PX_PER_FRAME = 24
const V2_LIFT_THRESHOLD_PX = 18

function activeTake(view: NodeRecord): SourceTake | undefined {
  const file = shownOf(view)
  if (!file?.path || file.field !== "video" || file.absent || orbitOf(file) || !file.sha256) return
  const version = view.asset?.prefixes?.find((take) => take.number === file.number)
  return { name: view.localName, file, takeId: version?.id, number: file.number }
}

/**
 * Immediate Video Timeline view state (`cl-1847` §1):
 * No `timelineOpen` toggle gate: which boxes open with it says `opens.ts`.
 */
export function videoView(view: NodeRecord, plays: boolean, inspectSource = false) {
  if (!isVideoTimelineNode(view)) return
  if (view.ui.focusTab === "chat") return

  const saved = valueIn(view, FIELD)
  const take = activeTake(view)
  const seconds =
    [valueIn(view, "duration_s"), valueIn(view, "duration")]
      .map(Number)
      .find((n) => n > 0 && Number.isFinite(n)) ?? 15

  const parsed = parseVideoPlan(saved, take, seconds)
  if (parsed.invalid) return { invalid: true as const }
  const plan = parsed.plan
  const films = view.asset?.films ?? []
  const firstSrc = plan.edit_sources?.[0]
  const matchesSource = Boolean(take && firstSrc && firstSrc.sha256 === digestOf(take.file))
  const differsFromSource = Boolean(plays && take && firstSrc && !matchesSource)
  const hasPlayableFilm = plan.shots.some((s) => Boolean(playingFilmForShot(films, s.id)))
  const hasEditSource = (plan.edit_sources?.length ?? 0) > 0
  const hasAnyContent = plan.shots.length > 0 || hasEditSource
  // Keep showing an existing box's finished take when drawing the first unrendered shot(s)
  // until at least one shot has a playable film (or user explicitly switches to Timeline).
  const defaultShowTake = Boolean(take && (!hasAnyContent || differsFromSource || (!hasPlayableFilm && !hasEditSource)))
  const showingTake = Boolean(take && hasAnyContent && (defaultShowTake ? !inspectSource : inspectSource))
  const direct = Boolean(take && (!hasAnyContent || showingTake))
  const canTogglePlayer = Boolean(take && hasAnyContent)
  return {
    invalid: false as const,
    plan,
    direct,
    take,
    differsFromSource,
    showingTake,
    canTogglePlayer,
    defaultShowTake,
  }
}

function sources(store: CanvasStore, view: NodeRecord, shown?: SourceTake) {
  const all: SourceTake[] = []
  const add = (name: string, number: number) => {
    const version = store.get(name)?.asset?.prefixes?.find((take) => take.number === number)
    const file = version?.main
    if (!file || !file.path || file.absent || file.field !== "video" || version.failure) return
    all.push({ name: `${name}.${number}`, file, takeId: version.id, number })
  }
  for (const take of view.asset?.prefixes ?? []) add(view.localName, take.number)
  if (shown && !all.some((t) => t.takeId === shown.takeId && t.file.sha256 === shown.file.sha256)) all.unshift(shown)
  for (const item of store.videoTakes(view.localName)) add(item.name, item.number)
  return all
}

/** Build a playable visual timeline layout (V2 overlay composites over V1 from `asset.films`, falling back to Edit Source or Gap). */
function buildPreviewLayout(
  plan: VideoPlanV2,
  available: readonly SourceTake[],
  films: readonly ShotFilm[],
  fps: number,
): Layout {
  const byDigest = new Map<string, SourceTake>()
  for (const src of available) byDigest.set(digestOf(src.file), src)

  // Collect interval boundaries across V2, V1, and Edit Source clips
  const cuts = new Set<number>([0, plan.frames])
  for (const c of plan.clips) {
    cuts.add(Math.max(0, Math.min(plan.frames, c.at)))
    cuts.add(Math.max(0, Math.min(plan.frames, c.at + (c.out - c.in))))
  }
  for (const es of plan.edit_sources ?? []) {
    cuts.add(Math.max(0, Math.min(plan.frames, es.at)))
    cuts.add(Math.max(0, Math.min(plan.frames, es.at + (es.out - es.in))))
  }
  const points = [...cuts].sort((a, b) => a - b)

  const pieces: ClipNow[] = []
  const pushGap = (frames: number) => {
    if (frames <= 0) return
    const prev = pieces[pieces.length - 1]
    if (prev && prev.clip === "") {
      prev.out = (prev.out ?? 0) + frames
    } else {
      pieces.push({ name: "Gap", clip: "", in: 0, out: frames })
    }
  }

  for (let i = 0; i + 1 < points.length; i++) {
    const start = points[i]!
    const end = points[i + 1]!
    const len = end - start
    if (len <= 0) continue

    const v2 = plan.clips.find((c) => (c.track ?? "V1") === "V2" && c.at <= start && c.at + (c.out - c.in) >= end)
    const v1 = plan.clips.find((c) => (c.track ?? "V1") === "V1" && c.at <= start && c.at + (c.out - c.in) >= end)
    const es = (plan.edit_sources ?? []).find((e) => e.at <= start && e.at + (e.out - e.in) >= end)

    const resolveShotFilm = (clip: TimelineClip | undefined): { readonly piece: ClipNow; readonly tailGap: number } | null => {
      if (!clip) return null
      const shot = shotById(plan, clip.shot_id)
      if (!shot) return null
      const film = playingFilmForShot(films, shot.id)
      if (!film) return null
      const main = film.main
      const fileFrames = Math.max(framesIn(main, fps), film.offset + film.holds)
      const inFrame = (film.offset ?? 0) + clip.in + (start - clip.at)
      if (inFrame >= fileFrames) return null
      const playableEnd = Math.min(fileFrames, inFrame + len)
      const playedLen = playableEnd - inFrame
      if (playedLen <= 0) return null
      return {
        piece: {
          name: shotDisplayLabel(shot),
          clip: shot.id,
          path: main.path,
          sha256: main.sha256,
          width: main.width,
          height: main.height,
          field: "video",
          in: inFrame,
          out: playableEnd,
          holds: fileFrames,
        },
        tailGap: len - playedLen,
      }
    }

    const resolved = resolveShotFilm(v2) ?? resolveShotFilm(v1)
    if (resolved) {
      pieces.push(resolved.piece)
      if (resolved.tailGap > 0) pushGap(resolved.tailGap)
      continue
    }
    if (es) {
      const src = byDigest.get(es.sha256)
      if (src) {
        const offset = es.in + (start - es.at)
        pieces.push({
          name: es.source_mention || src.name,
          clip: es.id,
          path: src.file.path,
          sha256: src.file.sha256,
          width: src.file.width,
          height: src.file.height,
          field: "video",
          in: offset,
          out: offset + len,
          holds: framesIn(src.file, fps),
        })
        continue
      }
    }
    pushGap(len)
  }

  return lay(pieces, fps, 1)
}

type View = NonNullable<ReturnType<typeof videoView>>

/** Direct-take Transport mounted inside `<FocusFrame>` so `useFullScreen(true)` and live `playback.length` stay active. */
function DirectTransport({
  playback,
  frames,
  fps,
  pinFrame,
}: {
  readonly playback: VideoPlayback
  readonly frames: number
  readonly fps: number
  readonly pinFrame: ReactNode
}) {
  const length = useSignal(playback.length)
  const full = Boolean(useFullScreen()?.full)
  useEffect(() => {
    playback.full.set(full)
    return () => playback.full.set(false)
  }, [playback, full])
  return <Transport playback={playback} frames={frames || length} fps={fps} pinFrame={pinFrame} />
}

export function VideoTimeline({
  view,
  mode,
  onInspectSource,
  directMedia,
  frameAspect,
  framePixels,
}: {
  readonly view: NodeRecord
  readonly mode: View
  readonly onInspectSource: (open: boolean) => void
  readonly directMedia?: ReactNode
  readonly frameAspect?: number
  readonly framePixels?: { width: number; height: number }
}) {
  if (mode.invalid) {
    return (
      <div id="panel-video" role="tabpanel" aria-labelledby="tab-video" className="tl canvas-control video-plan" data-invalid="true">
        <div role="alert" className="video-plan-invalid">
          This timeline needs a newer editor. Its data is unchanged.
        </div>
      </div>
    )
  }
  return (
    <TimelineWorkspace
      view={view}
      {...mode}
      onInspectSource={onInspectSource}
      directMedia={directMedia}
      frameAspect={frameAspect}
      framePixels={framePixels}
    />
  )
}

function TimelineWorkspace({
  view,
  plan,
  direct,
  take,
  showingTake,
  canTogglePlayer,
  defaultShowTake,
  onInspectSource,
  directMedia,
  frameAspect,
  framePixels,
}: {
  readonly view: NodeRecord
  readonly plan: VideoPlanV2
  readonly direct: boolean
  readonly take?: SourceTake
  readonly differsFromSource: boolean
  readonly showingTake: boolean
  readonly canTogglePlayer: boolean
  readonly defaultShowTake: boolean
  readonly onInspectSource: (open: boolean) => void
  readonly directMedia?: ReactNode
  readonly frameAspect?: number
  readonly framePixels?: { width: number; height: number }
}) {
  const store = useCanvasStore()
  const { client } = useConnection()
  const names = useSignal(store.names)
  const [preview] = useState(() => new Preview(client, store.projectId))

  const name = view.localName
  const fps = rateOf(plan)
  const films = view.asset?.films ?? []
  const player = store.playbackOf(name, take?.file.fps ?? FPS)
  const playback: Playback = direct ? player : preview
  const currentFrame = useSignal(playback.frame)

  const [viewMode, setViewMode] = useState<"timeline" | "causal">("timeline")
  const [orphansOpen, setOrphansOpen] = useState(false)
  const [selectedClipId, setSelectedClipId] = useState<string | null>(() => plan.clips[0]?.id ?? null)
  const [selectedShotId, setSelectedShotId] = useState<string | null>(
    () => plan.clips[0]?.shot_id ?? plan.shots[0]?.id ?? null,
  )
  const [selectedEditSourceId, setSelectedEditSourceId] = useState<string | null>(null)
  const [selectedAudioId, setSelectedAudioId] = useState<string | null>(null)
  const [focusPromptOnSelect, setFocusPromptOnSelect] = useState(false)
  const [selectedKfIndex, setSelectedKfIndex] = useState<number | null>(null)
  const [tool, setTool] = useState<"select" | "razor">("select")
  const [snapEnabled, setSnapEnabled] = useState(true)
  const [zoom, setZoom] = useState<number | null>(null) // null = Fit
  const [room, setRoom] = useState(640)
  const [hoveredShotId, setHoveredShotId] = useState<string | null>(null)
  const [blastRadiusMode, setBlastRadiusMode] = useState(false)
  const [pinMenuOpen, setPinMenuOpen] = useState(false)
  const [razorPreviewFrame, setRazorPreviewFrame] = useState<number | null>(null)
  const [snapGuideFrame, setSnapGuideFrame] = useState<number | null>(null)
  const [kfDropPreview, setKfDropPreview] = useState<{ clipId: string; atS: number; leftPx: number } | null>(null)
  const [editSourceHover, setEditSourceHover] = useState<EditSourceClip | null>(null)
  const [refSaveCount, setRefSaveCount] = useState(0)

  // Hover debounce (80ms enter / 120ms leave, cl-1847 §4.1)
  const hoverTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  const scheduleHoverShot = useCallback((nextId: string | null) => {
    clearTimeout(hoverTimer.current)
    hoverTimer.current = setTimeout(() => setHoveredShotId(nextId), nextId ? 80 : 120)
  }, [])
  useEffect(() => () => clearTimeout(hoverTimer.current), [])

  // Honor cross-tab shot jump requests from `Chat` diff chips
  const requestedShotId = view.ui.focusedShotId
  useEffect(() => {
    if (!requestedShotId) return
    const targetShot = shotById(plan, requestedShotId)
    const firstClip = clipsForShot(plan, requestedShotId)[0]
    if (targetShot) setSelectedShotId(targetShot.id)
    if (firstClip) {
      setSelectedClipId(firstClip.id)
      playback.seek(firstClip.at)
    }
    store.patchUi(name, { focusedShotId: undefined })
  }, [requestedShotId, plan, playback, store, name])

  // Clear stale clip / shot / media track selection if deleted externally
  useEffect(() => {
    if (selectedClipId && !clipById(plan, selectedClipId)) {
      setSelectedClipId(null)
    }
    if (selectedShotId && !shotById(plan, selectedShotId)) {
      setSelectedShotId(null)
    }
    if (selectedEditSourceId && !(plan.edit_sources ?? []).some((e) => e.id === selectedEditSourceId)) {
      setSelectedEditSourceId(null)
    }
    if (selectedAudioId && !(plan.audio_tracks ?? []).some((a) => a.id === selectedAudioId)) {
      setSelectedAudioId(null)
    }
  }, [plan, selectedClipId, selectedShotId, selectedEditSourceId, selectedAudioId])

  // Drag states (rubber-band draw on empty V1, clip reorder / V2 lift, clip edge trim)
  const [drawRange, setDrawRange] = useState<{ start: number; end: number } | null>(null)
  const drawRef = useRef<{ pointerId: number; anchorFrame: number } | null>(null)

  const [dragClip, setDragClip] = useState<{
    clipId: string
    at: number
    track: VideoTrack
    liftingToV2: boolean
  } | null>(null)
  const dragClipRef = useRef<{
    pointerId: number
    clipId: string
    startX: number
    startY: number
    origAt: number
    origTrack: VideoTrack
    moved: boolean
    currentAt: number
    currentTrack: VideoTrack
  } | null>(null)

  const [trimPreview, setTrimPreview] = useState<{ clipId: string; plan: VideoPlanV2; edgeFrame: number } | null>(null)
  const trimRef = useRef<{
    pointerId: number
    clipId: string
    side: "start" | "end"
    startX: number
    base: VideoPlanV2
    candidate: VideoPlanV2
    deltaFrames: number
    edgeFrame: number
  } | null>(null)

  const scrollEl = useRef<HTMLDivElement>(null)
  const trackEl = useRef<HTMLDivElement>(null)
  const v1RowEl = useRef<HTMLDivElement>(null)
  const rootEl = useRef<HTMLDivElement>(null)

  useLayoutEffect(() => {
    if (viewMode !== "timeline") return
    const el = scrollEl.current
    if (!el) return
    const measure = () => setRoom(Math.max(320, el.clientWidth - 96))
    const watcher = new ResizeObserver(measure)
    watcher.observe(el)
    measure()
    return () => watcher.disconnect()
  }, [viewMode])

  const displayPlan = trimPreview?.plan ?? plan
  const available = useMemo(() => sources(store, view, take), [store, view, take, names])
  const previewLayout = useMemo(
    () => buildPreviewLayout(displayPlan, available, films, fps),
    [displayPlan, available, films, fps],
  )

  useLayoutEffect(() => {
    if (direct) return
    preview.edit(previewLayout, fps)
    preview.seek(Math.min(player.frame.get(), Math.max(0, displayPlan.frames - 1)))
    return () => {
      const f = preview.frame.get()
      preview.stop()
      player.seek(f)
    }
  }, [preview, player, direct, fps, displayPlan.frames, previewLayout])

  const visualFrames = Math.max(displayPlan.frames, Math.round(fps * 15))
  const minScale = room / Math.max(visualFrames, 1)
  const scale = zoom === null ? minScale : Math.max(minScale, Math.min(MAX_PX_PER_FRAME, zoom))
  const trackWidth = Math.max(room, Math.ceil(visualFrames * scale))

  const laneLayout = useMemo(
    () => computeLaneLayout(displayPlan, { draggingToV2: Boolean(dragClip?.liftingToV2) }),
    [displayPlan, dragClip?.liftingToV2],
  )

  const graph = useMemo(() => buildDependencyGraph(displayPlan), [displayPlan])
  const cycle = useMemo(() => findCycles(displayPlan, graph), [displayPlan, graph])

  // Derive per-shot live build status & waiting-on blockers from Calcifer `asset.films`
  const blockedNode = Boolean(
    view.ui.waiting || view.ui.queued || isRenderAsked(view) || view.asset?.making?.length || takingOf(view).length,
  )
  const statusByShot = useMemo(() => {
    const map = new Map<string, ShotBuildStatus>()
    for (const shot of displayPlan.shots) {
      const film = playingFilmForShot(films, shot.id)
      if (film && film.suits) map.set(shot.id, "ready")
      else if (film) map.set(shot.id, "stale")
      else if (blockedNode) map.set(shot.id, "queued")
      else map.set(shot.id, "draft")
    }
    return map
  }, [displayPlan.shots, films, blockedNode])

  const orphans = useMemo(() => orphanedFilms(displayPlan, films), [displayPlan, films])

  const waitingMap = useMemo(
    () => waitingOnShots(displayPlan, graph, statusByShot),
    [displayPlan, graph, statusByShot],
  )

  const explicitClip = selectedClipId ? (clipById(displayPlan, selectedClipId) ?? null) : null
  const selectedShot =
    (selectedShotId ? shotById(displayPlan, selectedShotId) : undefined) ??
    (explicitClip ? shotById(displayPlan, explicitClip.shot_id) : undefined) ??
    null
  const selectedClip =
    explicitClip ?? (selectedShot ? (clipsForShot(displayPlan, selectedShot.id)[0] ?? null) : null)
  const activeShotId = hoveredShotId ?? selectedShot?.id ?? null

  const selectClipAndShot = useCallback(
    (clipId: string | null, nextPlan: VideoPlanV2 = plan) => {
      setSelectedClipId(clipId)
      const clip = clipId ? clipById(nextPlan, clipId) : undefined
      setSelectedShotId(clip ? clip.shot_id : null)
      if (clipId !== null) {
        setSelectedEditSourceId(null)
        setSelectedAudioId(null)
      }
    },
    [plan],
  )

  const selectShotOnly = useCallback(
    (shotId: string | null, nextPlan: VideoPlanV2 = plan) => {
      setSelectedShotId(shotId)
      const first = shotId ? clipsForShot(nextPlan, shotId)[0] : undefined
      setSelectedClipId(first?.id ?? null)
      if (shotId !== null) {
        setSelectedEditSourceId(null)
        setSelectedAudioId(null)
      }
    },
    [plan],
  )

  const arcs = useMemo(
    () =>
      deriveArcGeometries(displayPlan, graph, {
        activeShotId,
        blastRadiusMode,
        scale,
        laneHeight: ARC_LANE_HEIGHT,
      }),
    [displayPlan, graph, activeShotId, blastRadiusMode, scale],
  )

  // Neighborhood for selective clip dimming (0.45 opacity on unrelated clips)
  const activeNeighborhood = useMemo(() => {
    if (!activeShotId) return null
    const up = upstreamShots(graph, activeShotId)
    const down = downstreamShots(graph, activeShotId)
    const hasDeps = up.direct.size > 0 || down.direct.size > 0
    if (!hasDeps) return null
    const related = new Set<string>([activeShotId, ...up.direct, ...down.direct])
    if (blastRadiusMode) {
      for (const id of down.transitive) related.add(id)
    }
    return { related, up: up.direct, down: down.direct }
  }, [activeShotId, graph, blastRadiusMode])

  // Snap target pool (playhead, clip boundaries, audio beats, major ruler ticks)
  const snapTargets = useMemo(() => {
    const targets: number[] = [currentFrame]
    for (const c of displayPlan.clips) {
      targets.push(c.at, c.at + (c.out - c.in))
    }
    for (const es of displayPlan.edit_sources ?? []) {
      targets.push(es.at, es.at + (es.out - es.in))
    }
    for (const a of displayPlan.audio_tracks ?? []) {
      targets.push(a.at, a.at + Math.round((a.out_s - a.in_s) * fps))
    }
    const { major } = marks(scale, fps)
    for (let f = 0; f <= visualFrames; f += major) targets.push(f)
    return targets
  }, [currentFrame, displayPlan, fps, scale, visualFrames])

  const saved = valueIn(view, FIELD)
  const commitPlan = useCallback(
    (next: VideoPlanV2 | null, draft = false): boolean => {
      const current = store.getById(view.id)
      if (!current || !store.active) return false
      const currentPersisted = valueIn(current, FIELD)
      if (!draft && !deepEqualDraftValue(currentPersisted, saved)) {
        say("This timeline has changed. Review the latest version before editing.")
        return false
      }
      const isEmptyPayload = Boolean(
        next &&
          next.frames === 0 &&
          next.shots.length === 0 &&
          next.clips.length === 0 &&
          !(next.edit_sources?.length) &&
          !(next.audio_tracks?.length),
      )
      const long = next && tooLong(next)
      if (long) {
        say(`${shotDisplayLabel(long)} is longer than 15 seconds. Until it's shorter it can't be split or continued, and it takes no references or pinned pictures.`)
        return false
      }
      const persisted = isEmptyPayload ? null : next
      // Skip saving and never push a phantom client Undo step when the canonical plan is identical.
      if (canonicalPlanJson(persisted) === canonicalPlanJson(currentPersisted ?? null)) {
        return false
      }
      if (draft) store.setDraft(current.localName, FIELD, persisted)
      else {
        setRefSaveCount((n) => n + 1)
        void store.setField(current.localName, FIELD, persisted).finally(() => {
          setRefSaveCount((n) => Math.max(0, n - 1))
        })
      }
      if (!persisted) store.patchUi(current.localName, { newTimeline: true })
      return true
    },
    [store, view.id, saved],
  )

  // Drop canvas media cards onto the empty or active timeline (`LET_GO`)
  useEffect(() => {
    const el = rootEl.current
    if (!el) return
    const onLetGo = (event: Event) => {
      const { load } = (event as LetGo).detail
      if (!load.name) return
      const dropped = store.get(load.name)
      const file = dropped ? shownOf(dropped) : null
      if (!dropped?.asset || !file?.sha256) return
      event.stopPropagation()

      const kind = dropped.asset.fields?.character ? "character" : dropped.asset.kind
      if (kind === "video") {
        const len = Math.max(1, framesIn(file, fps))
        const added = addEditSourceDrop(plan, {
          sha256: digestOf(file),
          frames: len,
          sourceMention: `<Edit:${dropped.localName}>`,
          prompt: `Edit <Edit:${dropped.localName}>`,
        })
        if (commitPlan(added.plan)) {
          selectClipAndShot(added.clipId, added.plan)
          say(`Attached ${dropped.localName} on Edit Source + created matching V1 shot`)
        }
      } else if (kind === "audio") {
        const durS = file.duration_ms ? file.duration_ms / 1000 : 15
        const res = addAudioTrackDrop(plan, {
          sha256: digestOf(file),
          durationS: durS,
          sourceMention: `<${dropped.localName}>`,
        })
        if (!res.ok) {
          say(res.reason)
          return
        }
        if (commitPlan(res.plan)) {
          say(`Added ${dropped.localName} to Audio lane ${res.lane + 1}`)
        }
      } else if (kind === "image" || kind === "character") {
        if (selectedShot) {
          if (kind === "character") {
            commitPlan(addShotRef(plan, selectedShot.id, { kind: "mention", mention: `<${dropped.localName}>` }))
          } else {
            const res = pinKeyframe(plan, selectedShot.id, { image: `<${dropped.localName}>`, at_s: 0 })
            if (res.ok) commitPlan(res.plan)
            else say(res.reason)
          }
        } else {
          const added = addShotAndClip(plan, {
            at: 0,
            frames: DEFAULT_SHOT_FRAMES,
            ...(kind === "character"
              ? { refs: [{ kind: "mention", mention: `<${dropped.localName}>` }] }
              : { keyframes: [{ image: `<${dropped.localName}>`, at_s: 0 }] }),
          })
          if (commitPlan(added.plan)) {
            selectClipAndShot(added.clipId, added.plan)
            say(kind === "character" ? `Created Shot 1 with <${dropped.localName}> in References` : `Created Shot 1 with <${dropped.localName}> pinned at 0:00`)
          }
        }
      }
    }
    el.addEventListener(LET_GO, onLetGo)
    return () => el.removeEventListener(LET_GO, onLetGo)
  }, [store, plan, fps, selectedShot, commitPlan])

  // Compute active Scrub-and-Pin frame under playhead (typed frame ref; zero non-existent `/frame-ref` URLs)
  const activePinFrame = useMemo<ActivePinFrame | null>(() => {
    const v2Hit = displayPlan.clips.find(
      (c) => (c.track ?? "V1") === "V2" && currentFrame >= c.at && currentFrame < c.at + (c.out - c.in),
    )
    const v1Hit = displayPlan.clips.find(
      (c) => (c.track ?? "V1") === "V1" && currentFrame >= c.at && currentFrame < c.at + (c.out - c.in),
    )
    const hit = v2Hit ?? v1Hit
    if (hit) {
      const shot = shotById(displayPlan, hit.shot_id)
      if (shot) {
        const localFrame = hit.in + (currentFrame - hit.at)
        const atS = Math.round((localFrame / fps) * 10) / 10
        const selector: FrameSelector = { by: "seconds", at_s: atS }
        return {
          shotId: shot.id,
          sourceBase: shot.id,
          label: shotDisplayLabel(shot),
          selector,
        }
      }
    }
    if (take) {
      const atS = Math.round((currentFrame / fps) * 10) / 10
      const selector: FrameSelector = { by: "seconds", at_s: atS }
      return {
        sourceBase: take.number !== undefined ? `${name}.${take.number}` : name,
        label: take.number !== undefined ? `${name} v${take.number}` : name,
        selector,
      }
    }
    return null
  }, [displayPlan, currentFrame, fps, name, take])

  const exportCurrentPngToCanvas = useCallback(() => {
    const project = store.projectId
    if (!project || !store.active || store.focusedName.get() !== name) return
    try {
      const captured = direct
        ? player.capture(take?.file.fps, take?.file.frames)
        : preview.capture()
      const label = take?.number !== undefined ? `take${take.number}` : "preview"
      const filename = `${name}_${label}_${captured.frame == null ? "view" : `f${captured.frame}`}.png`
      const readyFile = captured.png.then((blob) => new File([blob], filename, { type: "image/png" }))
      store.ports.placeFiles(
        { name: filename, aspect: captured.aspect, ready: readyFile },
        {
          saved: (savedName) => {
            if (!store.active || store.projectId !== project) return
            const sha256 = store.get(savedName)?.asset?.sha256
            say(`Exported <${savedName}> to canvas`, undefined, {
              project,
              picture: sha256 ? { project, sha256 } : undefined,
            })
          },
        },
        name,
      )
    } catch (error) {
      if (store.active) say("Couldn't export this frame", error, { project })
    }
  }, [store, name, direct, player, preview, take])

  // Actions
  const handleAddShot = (prompt = "", frames = DEFAULT_SHOT_FRAMES, at?: number) => {
    const res = addShotAndClip(plan, { prompt, frames, at })
    if (commitPlan(res.plan)) {
      selectClipAndShot(res.clipId, res.plan)
      setFocusPromptOnSelect(true)
      playback.seek(clipById(res.plan, res.clipId)?.at ?? 0)
    }
  }

  const handleContinueShot = (sourceShotId: string) => {
    const sourceShot = shotById(plan, sourceShotId)
    if (!sourceShot) return
    if (sourceShot.frames < 22) {
      say("Source shot must be at least 22 frames to continue motion.")
      return
    }
    if (isEditShot(plan, sourceShot.id)) {
      say("Edit Source shots cannot be continued directly.")
      return
    }
    const v1Slices = clipsForShot(plan, sourceShot.id).filter((c) => (c.track ?? "V1") === "V1")
    const lastSlice = v1Slices[v1Slices.length - 1]
    const preferredAt = lastSlice ? lastSlice.at + (lastSlice.out - lastSlice.in) : undefined
    const res = addShotAndClip(plan, {
      at: preferredAt,
      frames: DEFAULT_SHOT_FRAMES,
      continueFrom: { shot_id: sourceShot.id, carried_frames: 22 },
    })
    if (commitPlan(res.plan)) {
      selectClipAndShot(res.clipId, res.plan)
      setFocusPromptOnSelect(true)
      playback.seek(clipById(res.plan, res.clipId)?.at ?? 0)
    }
  }

  const handleJumpToSliceFromCausal = (shotId: string, clipId: string, atFrame: number) => {
    setViewMode("timeline")
    setSelectedShotId(shotId)
    setSelectedClipId(clipId)
    setFocusPromptOnSelect(false)
    playback.seek(atFrame)
  }

  const handleRazorSplit = (clipId: string, splitFrame: number) => {
    const clip = clipById(plan, clipId)
    if (clip && isEditShot(plan, clip.shot_id)) {
      say("Edit Source shots stay frame-locked 1:1 to their source clip and cannot be razor-split.")
      return
    }
    const res = razorSplitClip(plan, clipId, splitFrame)
    if (!res) return
    if (commitPlan(res.plan)) {
      selectClipAndShot(res.rightClipId, res.plan)
      setFocusPromptOnSelect(false)
    }
  }

  const handleSplitAtPlayhead = () => {
    const hit = plan.clips.find(
      (c) => currentFrame > c.at && currentFrame < c.at + (c.out - c.in),
    )
    if (hit && isEditShot(plan, hit.shot_id)) {
      say("Edit Source shots stay frame-locked 1:1 to their source clip and cannot be razor-split.")
      return
    }
    const res = razorSplitAtFrame(plan, currentFrame)
    if (!res) {
      say("Move the playhead inside a clip to split it.")
      return
    }
    if (commitPlan(res.plan)) {
      selectClipAndShot(res.rightClipId, res.plan)
      setFocusPromptOnSelect(false)
    }
  }

  const handleMakeIndependent = (clipId: string) => {
    const res = makeIndependentShot(plan, clipId)
    if (!res) return
    if (commitPlan(res.plan)) {
      selectClipAndShot(clipId, res.plan)
      say(`Detached slice into independent ${shotDisplayLabel(shotById(res.plan, res.newShotId) ?? { id: res.newShotId, frames: 1, prompt: "" })}`)
    }
  }

  const handleToggleSeam = (prevClipId: string, nextClipId: string) => {
    const res = toggleSeamContinuity(plan, prevClipId, nextClipId)
    if (!res.ok) {
      if (res.message) say(res.message)
      return
    }
    if (commitPlan(res.plan) && res.message) {
      say(res.message)
    }
  }

  const handleRemoveEditSource = (editSourceId: string) => {
    const next = removeEditSource(plan, editSourceId)
    if (commitPlan(next)) {
      if (selectedEditSourceId === editSourceId) setSelectedEditSourceId(null)
      say("Removed source video (Ctrl+Z to undo)")
    }
  }

  const handleRemoveAudioTrack = (audioId: string) => {
    const next = removeAudioTrack(plan, audioId)
    if (commitPlan(next)) {
      if (selectedAudioId === audioId) setSelectedAudioId(null)
      say("Removed sound track (Ctrl+Z to undo)")
    }
  }

  const handleUpdateRefSelector = useCallback(
    (shotId: string, idx: number, selector: FrameSelector) => {
      const current = store.getById(view.id)
      if (!current || !store.active) return
      const currentPersisted = valueIn(current, FIELD)
      const liveSeconds =
        [valueIn(current, "duration_s"), valueIn(current, "duration")]
          .map(Number)
          .find((n) => n > 0 && Number.isFinite(n)) ?? 15
      const parsedLive = parseVideoPlan(currentPersisted, take, liveSeconds)
      if (parsedLive.invalid) return
      const nextPlan = updateShotRefSelector(parsedLive.plan, shotId, idx, selector)
      if (canonicalPlanJson(nextPlan) === canonicalPlanJson(currentPersisted ?? null)) return
      setRefSaveCount((n) => n + 1)
      void store.setField(current.localName, FIELD, nextPlan).finally(() => {
        setRefSaveCount((n) => Math.max(0, n - 1))
      })
    },
    [store, view.id, take],
  )

  const handleSwapRefWithPicture = useCallback(
    (shotId: string, idx: number, pictureMention: string) => {
      const current = store.getById(view.id)
      if (!current || !store.active) return
      const currentPersisted = valueIn(current, FIELD)
      const liveSeconds =
        [valueIn(current, "duration_s"), valueIn(current, "duration")]
          .map(Number)
          .find((n) => n > 0 && Number.isFinite(n)) ?? 15
      const parsedLive = parseVideoPlan(currentPersisted, take, liveSeconds)
      if (parsedLive.invalid) return
      const nextPlan = replaceShotRefWithPicture(parsedLive.plan, shotId, idx, pictureMention)
      if (canonicalPlanJson(nextPlan) === canonicalPlanJson(currentPersisted ?? null)) return
      setRefSaveCount((n) => n + 1)
      void store.setField(current.localName, FIELD, nextPlan).finally(() => {
        setRefSaveCount((n) => Math.max(0, n - 1))
      })
    },
    [store, view.id, take],
  )

  const handlePinAsRef = (targetShotId: string, frame: ActivePinFrame) => {
    if (frame.shotId && wouldCreateCycle(plan, { fromShot: frame.shotId, toShot: targetShotId })) {
      say("Cannot pin this frame: it would create a dependency loop.")
      return
    }
    const ref: ShotRef = frame.shotId
      ? { kind: "shot_frame", shot_id: frame.shotId, selector: frame.selector }
      : { kind: "mention", mention: `<${framePointToken(frame.sourceBase, frame.selector)}>` }
    if (commitPlan(addShotRef(plan, targetShotId, ref))) {
      say(`Added ${frame.label} · ${formatFramePoint(frame.selector)} to References`)
    }
  }

  const handlePinAsKeyframe = (targetShotId: string, frame: ActivePinFrame, atS: number) => {
    if (frame.shotId && wouldCreateCycle(plan, { fromShot: frame.shotId, toShot: targetShotId })) {
      say("Cannot pin keyframe: it would create a dependency loop.")
      return
    }
    const token = `<${framePointToken(frame.sourceBase, frame.selector)}>`
    const res = pinKeyframe(plan, targetShotId, { image: token, at_s: atS })
    if (!res.ok) {
      say(res.reason)
      return
    }
    if (commitPlan(res.plan)) {
      const targetClip = clipsForShot(res.plan, targetShotId)[0]
      if (targetClip) selectClipAndShot(targetClip.id, res.plan)
      else selectShotOnly(targetShotId, res.plan)
      say(`Pinned ${frame.label} · ${formatFramePoint(frame.selector)} as keyframe at ${formatDurationClean(atS)}`)
    }
  }

  const handlePinImageKeyframe = (targetShotId: string, imageMention: string, atS: number) => {
    const parsed = parseShotFrameRef(plan, imageMention)
    if (parsed && wouldCreateCycle(plan, { fromShot: parsed.shot.id, toShot: targetShotId })) {
      say("Cannot pin keyframe: it would create a dependency loop.")
      return
    }
    const res = pinKeyframe(plan, targetShotId, { image: imageMention, at_s: atS })
    if (!res.ok) {
      say(res.reason)
      return
    }
    if (commitPlan(res.plan)) {
      say(`Pinned ${imageMention} as keyframe at ${formatDurationClean(atS)}`)
    }
  }

  const handleBreakEdge = (edge: DepEdge) => {
    const next = removeDependencyEdge(plan, edge)
    if (commitPlan(next)) {
      say("Loop unlinked (Ctrl+Z to undo)")
    }
  }

  const handleJumpToShotFrame = (shotId: string, selector: FrameSelector) => {
    const targetShot = shotById(plan, shotId)
    const slices = clipsForShot(plan, shotId)
    if (!targetShot || !slices.length) return
    const targetLocalFrame = resolveSelectorFrame(targetShot, selector, fps)
    const slice = slices.find((c) => targetLocalFrame >= c.in && targetLocalFrame <= c.out) ?? slices[0]!
    const timelineFrame = slice.at + Math.max(0, Math.min(slice.out - slice.in - 1, targetLocalFrame - slice.in))
    selectClipAndShot(slice.id)
    setFocusPromptOnSelect(false)
    playback.seek(timelineFrame)
  }

  const handleJumpToShot = (shotId: string) => {
    const first = clipsForShot(plan, shotId)[0]
    setSelectedShotId(shotId)
    setFocusPromptOnSelect(false)
    if (first) {
      setSelectedClipId(first.id)
      playback.seek(first.at)
    } else {
      setSelectedClipId(null)
    }
  }

  const hasTimelineContent = displayPlan.shots.length > 0 || (displayPlan.edit_sources?.length ?? 0) > 0
  const willMake = view.asset?.will_make
  const wholeVideo = useMemo(() => videoButton(displayPlan, willMake), [displayPlan, willMake])
  const canRenderVideo = !blockedNode && !wholeVideo.refused && hasTimelineContent
  const renderVideoTitle = !hasTimelineContent ? "Add a shot to render video" : blockedNode ? "Render in progress" : wholeVideo.title

  const handleRenderVideo = () => {
    if (wholeVideo.refused) say(wholeVideo.refused)
    else store.run(name, { videoMakes: wholeVideo.makes })
  }

  const handleRenderShot = (shotId: string, makes?: string[]) => {
    // Regenerated, it's to be another film: with the seed it was made from it would be the same one.
    if (shotById(plan, shotId)?.seed != null && playingFilmForShot(films, shotId)) {
      const dropped = commitPlan({ ...plan, shots: plan.shots.map(({ seed, ...shot }) => (shot.id === shotId || seed == null ? shot : { ...shot, seed })) })
      if (!dropped) return
    }
    store.run(name, { videoShot: shotId, videoMakes: makes })
  }

  const handleChooseFilm = (filmId: string) => {
    const projectId = store.projectId
    if (!projectId) return
    const served = store.servedName(name)
    void client
      .chooseShotFilm(projectId, served, filmId)
      .then(() => {
        store.ports.readAgain([served], true)
      })
      .catch((error) => {
        say("Couldn't switch shot film", error)
      })
  }

  const handleDeleteFilm = (filmId: string) => {
    const projectId = store.projectId
    if (!projectId) return
    const served = store.servedName(name)
    const edit = crypto.randomUUID()
    void client
      .discardShotFilm(projectId, served, filmId, { edit, action: edit })
      .then(() => {
        store.newStep(`Deleted shot film on ${name}`, [name], edit, store.nodeScopeFor(name), view.id, true)
        store.ports.readAgain([served], true)
        say("Shot film deleted (Ctrl+Z to undo)")
      })
      .catch((error) => {
        say("Couldn't delete shot film", error)
      })
  }

  // Coordinate helpers
  const frameFromClientX = (clientX: number, altBypass = false): number => {
    const rect = trackEl.current?.getBoundingClientRect()
    if (!rect || !(scale > 0)) return 0
    const raw = Math.max(0, (clientX - rect.left) / scale)
    if (snapEnabled && !altBypass) {
      const snapped = findSnapFrame(raw, scale, snapTargets, 8)
      setSnapGuideFrame(snapped.snapped ? snapped.frame : null)
      return snapped.frame
    }
    setSnapGuideFrame(null)
    return Math.round(raw)
  }

  const seekAtPointer = (e: ReactPointerEvent) => {
    if (e.button !== 0 || !(scale > 0)) return
    const rect = trackEl.current?.getBoundingClientRect()
    if (!rect) return
    const at = Math.floor((e.clientX - rect.left) / scale)
    playback.seek(Math.max(0, Math.min(Math.max(0, displayPlan.frames - 1), at)))
  }

  // Ctrl/Cmd + Wheel zoom anchored at cursor frame
  const handleWheel = (e: WheelEvent<HTMLDivElement>) => {
    if (!(e.ctrlKey || e.metaKey)) return
    const scroller = scrollEl.current
    if (!scroller) return
    e.preventDefault()
    e.stopPropagation()
    const rect = scroller.getBoundingClientRect()
    const cursorX = e.clientX - rect.left + scroller.scrollLeft - 88
    const anchorFrame = cursorX / scale
    const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18
    const nextScale = Math.max(minScale, Math.min(MAX_PX_PER_FRAME, scale * factor))
    setZoom(nextScale <= minScale * 1.01 ? null : nextScale)
    requestAnimationFrame(() => {
      if (scrollEl.current) {
        scrollEl.current.scrollLeft = Math.max(0, anchorFrame * nextScale - (e.clientX - rect.left - 88))
      }
    })
  }

  // Empty V1 rubber-band shot draw
  const startRubberBand = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 || tool !== "select") return
    if ((e.target as Element).closest("button, .tl-v2-clip, .seam-pill, .kf-marker")) return
    if (displayPlan.clips.some((c) => (c.track ?? "V1") === "V1")) {
      seekAtPointer(e)
      selectClipAndShot(null)
      return
    }
    e.preventDefault()
    e.currentTarget.setPointerCapture(e.pointerId)
    const startFrame = frameFromClientX(e.clientX, e.altKey)
    drawRef.current = { pointerId: e.pointerId, anchorFrame: startFrame }
    setDrawRange({ start: startFrame, end: startFrame + 1 })
  }

  const moveRubberBand = (e: ReactPointerEvent<HTMLDivElement>) => {
    const d = drawRef.current
    if (!d || d.pointerId !== e.pointerId) return
    const curFrame = frameFromClientX(e.clientX, e.altKey)
    const rawStart = Math.min(d.anchorFrame, curFrame)
    const rawEnd = Math.max(d.anchorFrame, curFrame)
    const clampedEnd = Math.min(rawStart + MAX_DRAWN_SHOT_FRAMES, Math.max(rawStart + 1, rawEnd))
    setDrawRange({ start: rawStart, end: clampedEnd })
  }

  const endRubberBand = (e: ReactPointerEvent<HTMLDivElement>) => {
    const d = drawRef.current
    if (!d || d.pointerId !== e.pointerId) return
    drawRef.current = null
    setSnapGuideFrame(null)
    const range = drawRange
    setDrawRange(null)
    if (!range) return
    const len = range.end - range.start
    if (len < Math.max(6, Math.round(fps * 0.25))) {
      // Short click on empty V1 lane seeks playhead
      playback.seek(range.start)
      return
    }
    // Anchor the very first drawn shot cleanly at 0:00 so it never strands an unintended leading gap.
    const isFirstContent = plan.shots.length === 0 && !(plan.edit_sources?.length)
    const startAt = isFirstContent ? 0 : range.start
    handleAddShot("", Math.min(MAX_DRAWN_SHOT_FRAMES, len), startAt)
  }

  // Clip drag-to-reorder & lift onto V2 Cutaway
  const startClipDrag = (e: ReactPointerEvent, clip: TimelineClip) => {
    if (e.button !== 0) return
    if ((e.target as Element).closest(".plan-handle, .kf-marker, .seam-pill, .shot-wait-badge")) return
    e.stopPropagation()

    if (tool === "razor") {
      const splitFrame = frameFromClientX(e.clientX, e.altKey)
      handleRazorSplit(clip.id, splitFrame)
      setSnapGuideFrame(null)
      return
    }

    selectClipAndShot(clip.id)
    setFocusPromptOnSelect(false)
    setSelectedKfIndex(null)
    playback.seek(clip.at)

    e.currentTarget.setPointerCapture(e.pointerId)
    const origTrack: VideoTrack = clip.track ?? "V1"
    dragClipRef.current = {
      pointerId: e.pointerId,
      clipId: clip.id,
      startX: e.clientX,
      startY: e.clientY,
      origAt: clip.at,
      origTrack,
      moved: false,
      currentAt: clip.at,
      currentTrack: origTrack,
    }
  }

  const moveClipDrag = (e: ReactPointerEvent) => {
    const d = dragClipRef.current
    if (!d || d.pointerId !== e.pointerId) return
    const dx = e.clientX - d.startX
    const dy = e.clientY - d.startY
    if (!d.moved && Math.hypot(dx, dy) < 5) return
    d.moved = true

    const rawAt = Math.max(0, d.origAt + dx / scale)
    const snapped = snapEnabled && !e.altKey ? findSnapFrame(rawAt, scale, snapTargets, 8) : { frame: Math.round(rawAt), snapped: false }
    setSnapGuideFrame(snapped.snapped ? snapped.frame : null)

    // Detect lifting above V1's top threshold (-18px) to auto-reveal V2 Overlay track (with clean hysteresis)
    const v1Rect = v1RowEl.current?.getBoundingClientRect()
    const liftingToV2 = v1Rect
      ? d.currentTrack === "V2"
        ? e.clientY < v1Rect.top + 8
        : e.clientY < v1Rect.top - V2_LIFT_THRESHOLD_PX
      : dy < -V2_LIFT_THRESHOLD_PX
    const nextTrack: VideoTrack = liftingToV2 ? "V2" : "V1"
    d.currentAt = snapped.frame
    d.currentTrack = nextTrack
    setDragClip({ clipId: d.clipId, at: snapped.frame, track: nextTrack, liftingToV2: nextTrack === "V2" })
  }

  const endClipDrag = (e: ReactPointerEvent, commit: boolean) => {
    const d = dragClipRef.current
    if (!d || d.pointerId !== e.pointerId) return
    dragClipRef.current = null
    setDragClip(null)
    setSnapGuideFrame(null)
    if (!commit || !d.moved) return
    if (d.currentAt === d.origAt && d.currentTrack === d.origTrack) return

    const result = reorderClipWithSeamRepair(plan, d.clipId, d.currentAt, d.currentTrack)
    if (commitPlan(result.plan)) {
      for (const cleared of result.clearedSeams) {
        say(cleared.reason)
      }
      if (result.remainingCycle) {
        say("Dependency cycle detected — click ⚠ Cycle on the timeline to unlink.")
      }
    }
  }

  // Clip trim handles
  const startClipTrim = (e: ReactPointerEvent, clip: TimelineClip, side: "start" | "end") => {
    if (e.button !== 0 || !(scale > 0)) return
    e.preventDefault()
    e.stopPropagation()
    e.currentTarget.setPointerCapture(e.pointerId)
    selectClipAndShot(clip.id)
    setFocusPromptOnSelect(false)
    trimRef.current = {
      pointerId: e.pointerId,
      clipId: clip.id,
      side,
      startX: e.clientX,
      base: plan,
      candidate: plan,
      deltaFrames: 0,
      edgeFrame: side === "start" ? clip.at : clip.at + (clip.out - clip.in),
    }
  }

  const moveClipTrim = (e: ReactPointerEvent) => {
    const t = trimRef.current
    if (!t || t.pointerId !== e.pointerId) return
    const delta = Math.round((e.clientX - t.startX) / scale)
    const { plan: candidate, edgeFrame } = trimClip(t.base, t.clipId, t.side, delta)
    t.candidate = candidate
    t.deltaFrames = delta
    t.edgeFrame = edgeFrame
    playback.seek(Math.max(0, t.side === "start" ? edgeFrame : edgeFrame - 1))
    setTrimPreview({ clipId: t.clipId, plan: candidate, edgeFrame })
  }

  const endClipTrim = (e: ReactPointerEvent, commit: boolean) => {
    const t = trimRef.current
    if (!t || t.pointerId !== e.pointerId) return
    trimRef.current = null
    setTrimPreview(null)
    if (!commit || t.deltaFrames === 0) return

    // Recompute trim strictly against the latest live plan in store so concurrent script edits
    // saved meanwhile (another tab, Director chat, or CLI) are never clobbered.
    const current = store.getById(view.id)
    if (!current || !store.active) return
    const currentPersisted = valueIn(current, FIELD)
    const liveSeconds =
      [valueIn(current, "duration_s"), valueIn(current, "duration")]
        .map(Number)
        .find((n) => n > 0 && Number.isFinite(n)) ?? 15
    const parsedLive = parseVideoPlan(currentPersisted, take, liveSeconds)
    if (parsedLive.invalid) return
    const applied = applyTrimOnLatest(parsedLive.plan, t.clipId, t.side, t.deltaFrames)
    if (!applied.changed) return
    if (canonicalPlanJson(applied.plan) === canonicalPlanJson(currentPersisted ?? null)) return
    void store.setField(current.localName, FIELD, applied.plan)
  }

  // Drop draggable frame chip directly onto a clip -> pin keyframe at hovered `at_s`
  const handleClipDragOver = (e: DragEvent<HTMLDivElement>, clip: TimelineClip) => {
    if (!e.dataTransfer.types.includes(DRAG_FRAME_MIME)) return
    e.preventDefault()
    e.dataTransfer.dropEffect = "copy"
    const rect = e.currentTarget.getBoundingClientRect()
    const localX = Math.max(0, Math.min(rect.width, e.clientX - rect.left))
    const localFrames = localX / scale
    const atS = Math.round(((clip.in + localFrames) / fps) * 10) / 10
    setKfDropPreview({ clipId: clip.id, atS, leftPx: localX })
  }

  const handleClipDrop = (e: DragEvent<HTMLDivElement>, clip: TimelineClip) => {
    setKfDropPreview(null)
    const raw = e.dataTransfer.getData(DRAG_FRAME_MIME)
    if (!raw) return
    e.preventDefault()
    e.stopPropagation()
    try {
      const parsed = JSON.parse(raw) as DraggedTimelineFrame
      const rect = e.currentTarget.getBoundingClientRect()
      const localX = Math.max(0, Math.min(rect.width, e.clientX - rect.left))
      const atS = Math.round(((clip.in + localX / scale) / fps) * 100) / 100
      handlePinAsKeyframe(
        clip.shot_id,
        {
          shotId: parsed.shotId,
          sourceBase: parsed.sourceBase,
          label: parsed.sourceBase,
          selector: parsed.selector,
          thumbUrl: parsed.thumbUrl,
        },
        atS,
      )
    } catch {
      // Ignore malformed payload
    }
  }

  // Keyboard shortcuts strictly guarded out of text inputs (`cl-1847` §2.5)
  const handleKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const target = e.target as Element
    if (target.closest("input, select, textarea, [contenteditable]")) return
    if (e.key === "Delete" || e.key === "Backspace") {
      e.preventDefault()
      e.stopPropagation()
      if (!e.repeat) {
        if (selectedAudioId) {
          handleRemoveAudioTrack(selectedAudioId)
        } else if (selectedEditSourceId) {
          handleRemoveEditSource(selectedEditSourceId)
        } else if (selectedClip) {
          if (commitPlan(removeClip(plan, selectedClip.id))) {
            selectClipAndShot(null)
          }
        } else if (selectedShot) {
          if (commitPlan(removeShot(plan, selectedShot.id))) {
            selectShotOnly(null)
          }
        }
      }
      return
    }
    if (e.key === "Escape") {
      if (selectedClipId || selectedShotId || selectedEditSourceId || selectedAudioId || pinMenuOpen) {
        e.preventDefault()
        e.stopPropagation()
        setPinMenuOpen(false)
        setSelectedEditSourceId(null)
        setSelectedAudioId(null)
        selectClipAndShot(null)
      }
      return
    }
    if (target.closest("button") || e.altKey || e.metaKey || e.ctrlKey) return
    // Let focused Causal cards own Enter/Space/Arrow/Home/End keyboard navigation.
    if (target.closest(".causal-card")) return
    const key = e.key.toLowerCase()
    if (e.key === " ") playback.toggle()
    else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      const step = e.shiftKey ? 10 : 1
      playback.seek(Math.max(0, Math.min(Math.max(0, displayPlan.frames - 1), currentFrame + (e.key === "ArrowLeft" ? -step : step))))
    } else if (e.key === "Home") playback.seek(0)
    else if (e.key === "End") playback.seek(Math.max(0, displayPlan.frames - 1))
    else if (key === "g") setViewMode((m) => (m === "timeline" ? "causal" : "timeline"))
    else if (key === "s" && viewMode === "timeline") handleSplitAtPlayhead()
    else if (key === "v" && viewMode === "timeline") setTool("select")
    else if (key === "r" && viewMode === "timeline") setTool("razor")
    else if (key === "n" && viewMode === "timeline") setSnapEnabled((s) => !s)
    else if (key === "p" && activePinFrame) setPinMenuOpen((o) => !o)
    else return
    e.preventDefault()
    e.stopPropagation()
  }

  const v1Clips = useMemo(
    () => displayPlan.clips.filter((c) => (c.track ?? "V1") === "V1").sort((a, b) => a.at - b.at),
    [displayPlan.clips],
  )
  const v2Clips = useMemo(
    () => displayPlan.clips.filter((c) => (c.track ?? "V1") === "V2").sort((a, b) => a.at - b.at),
    [displayPlan.clips],
  )
  const seams = useMemo(() => adjoiningSeams(displayPlan), [displayPlan])
  const selectedAudioSlices = useMemo(
    () => (selectedClip ? audioSlicesUnder(displayPlan, selectedClip) : []),
    [displayPlan, selectedClip],
  )

  const missingMentions = useMemo(() => {
    const list = new Set(view.asset?.missing ?? [])
    if (selectedShot) {
      for (const mention of mentionsIn(selectedShot.prompt)) {
        if (store.mentionOf(mention, name)?.gone) list.add(mention)
      }
    }
    return [...list]
  }, [view.asset?.missing, selectedShot?.prompt, store, name, names])

  const quickDraft = view.ui.directorDraft ?? ""
  const getQuickDraftText = () => store.getById(view.id)?.ui.directorDraft ?? ""
  const getQuickDraftPasted = (): Pasted => store.getById(view.id)?.ui.directorDraftPasted ?? []
  const quickPastedTracker = usePastedRanges({
    getText: getQuickDraftText,
    getPasted: getQuickDraftPasted,
    onChange: (text, parts) => store.setDirectorDraft(name, text, parts),
  })
  const isEmptyTimeline = displayPlan.shots.length === 0
  const stageFile = take?.file
  const aspect = stageFile?.display_aspect || (stageFile?.width && stageFile.height ? stageFile.width / stageFile.height : 16 / 9)
  const pixels = stageFile?.width && stageFile.height ? { width: stageFile.width, height: stageFile.height } : undefined

  const pinFrameSlot = (
    <PinFrameMenu
      plan={displayPlan}
      activeFrame={activePinFrame}
      selectedShotId={selectedShot?.id ?? null}
      assetName={name}
      store={store}
      open={pinMenuOpen}
      onToggle={setPinMenuOpen}
      onPinAsRef={handlePinAsRef}
      onPinAsKeyframe={handlePinAsKeyframe}
      onPinImageKeyframe={handlePinImageKeyframe}
      onExportPng={exportCurrentPngToCanvas}
      canExportPng={Boolean(take || previewLayout.placed.some((p) => p.clip.path))}
    />
  )

  const renderClipCard = (clip: TimelineClip) => {
    const shot = shotById(displayPlan, clip.shot_id)
    if (!shot) return null
    const siblings = clipsForShot(displayPlan, shot.id)
    const colorIdx = shotColorIndex(displayPlan, shot.id)
    const isSelected = selectedClipId === clip.id
    const isShotGroupSelected = Boolean(selectedShot && shotNameKey(selectedShot.id) === shotNameKey(shot.id))
    const isShotGroupHovered = Boolean(hoveredShotId && shotNameKey(hoveredShotId) === shotNameKey(shot.id))
    const isDimmed = Boolean(activeNeighborhood && !activeNeighborhood.related.has(shot.id))
    const isUpstream = Boolean(activeNeighborhood?.up.has(shot.id))
    const isDownstream = Boolean(activeNeighborhood?.down.has(shot.id))
    const isDraggingThis = dragClip?.clipId === clip.id
    const isShort = shot.frames < MIN_RECOMMENDED_SHOT_FRAMES
    const clipLen = clip.out - clip.in
    const left = (isDraggingThis ? dragClip.at : clip.at) * scale
    const widthPx = Math.max(16, clipLen * scale)
    const blockers = waitingMap.get(shot.id) ?? []
    const status = statusByShot.get(shot.id) ?? "draft"

    // Resolve filmstrip from Calcifer `asset.films` (`plays`, starting at `offset`)
    const playingFilm = playingFilmForShot(films, shot.id)
    const filmFileFrames = playingFilm
      ? Math.max(framesIn(playingFilm.main, fps), playingFilm.offset + playingFilm.holds)
      : 0
    const stripIn = playingFilm ? (playingFilm.offset ?? 0) + clip.in : 0
    const stripOut = playingFilm ? Math.min(filmFileFrames, (playingFilm.offset ?? 0) + clip.out) : 0
    const stripPlace =
      playingFilm && stripOut > stripIn
        ? lay(
            [
              {
                name: shotDisplayLabel(shot),
                clip: shot.id,
                path: playingFilm.main.path,
                sha256: playingFilm.main.sha256,
                width: playingFilm.main.width,
                height: playingFilm.main.height,
                field: "video",
                in: stripIn,
                out: stripOut,
                holds: filmFileFrames,
              },
            ],
            fps,
            scale,
          ).placed[0]
        : undefined
    const isStaleFilm = Boolean(playingFilm && !playingFilm.suits)

    const sliceLabel =
      siblings.length > 1
        ? `${shotDisplayLabel(shot)} · ${formatDurationClean(clip.in / fps)}–${formatDurationClean(clip.out / fps)}`
        : shotDisplayLabel(shot)

    return (
      <div
        key={clip.id}
        className={[
          "tl-v2-clip",
          stripPlace && "has-strip",
          isStaleFilm && "is-stale-film",
          isSelected && "selected",
          isShotGroupSelected && "shot-group-active",
          isShotGroupHovered && "shot-group-hover",
          isDimmed && "dimmed",
          isUpstream && "dep-upstream-hi",
          isDownstream && "dep-downstream-hi",
          isDraggingThis && "dragging",
          tool === "razor" && "razor-mode",
        ]
          .filter(Boolean)
          .join(" ")}
        style={{
          left,
          width: widthPx,
          "--shot-color": `var(--shot-${colorIdx})`,
        } as CSSProperties}
        data-clip-id={clip.id}
        data-shot-id={shot.id}
        data-track={clip.track ?? "V1"}
        onPointerEnter={() => scheduleHoverShot(shot.id)}
        onPointerLeave={() => scheduleHoverShot(null)}
        onPointerDown={(e) => startClipDrag(e, clip)}
        onPointerMove={moveClipDrag}
        onPointerUp={(e) => endClipDrag(e, true)}
        onPointerCancel={(e) => endClipDrag(e, false)}
        onDragOver={(e) => handleClipDragOver(e, clip)}
        onDragLeave={() => setKfDropPreview((cur) => (cur?.clipId === clip.id ? null : cur))}
        onDrop={(e) => handleClipDrop(e, clip)}
      >
        {stripPlace && (
          <div className="tl-v2-strip" aria-hidden>
            <Strip place={stripPlace} scale={scale} />
          </div>
        )}
        <div className="tl-v2-clip-body">
          <div className="tl-v2-clip-head">
            <span className="tl-v2-clip-title">{sliceLabel}</span>
            <span className={`tl-v2-clip-dur${isShort ? " warn" : ""}`}>{formatDurationClean(clipLen / fps)}</span>
            {siblings.length > 1 && (
              <span className="tl-v2-link-badge" title={`Linked slice (${siblings.length} places share ${shotDisplayLabel(shot)})`}>
                {siblings.length}×
              </span>
            )}
          </div>
          {shot.prompt.trim() && (
            <div className="tl-v2-clip-prompt">{shot.prompt.trim()}</div>
          )}
          <div className="tl-v2-clip-foot">
            {blockers.length > 0 ? (
              <button
                type="button"
                className="shot-wait-badge"
                title={`Waiting on ${blockers.map((id) => shotDisplayLabel(shotById(displayPlan, id) ?? { id, frames: 1, prompt: "" })).join(", ")}`}
                onPointerDown={(e) => e.stopPropagation()}
                onClick={(e) => {
                  e.stopPropagation()
                  handleJumpToShot(blockers[0]!)
                }}
              >
                Waiting on{" "}
                {blockers.length === 1
                  ? shotDisplayLabel(shotById(displayPlan, blockers[0]!) ?? { id: blockers[0]!, frames: 1, prompt: "" })
                  : `${blockers.length} shots`}
              </button>
            ) : isStaleFilm ? (
              <span className="tl-v2-stale-tag" title="Made for earlier words — still plays until rendered again">
                Made for earlier words
              </span>
            ) : (
              <span className={`tl-v2-status-dot status-${status}`} title={status} />
            )}
          </div>
        </div>

        <KeyframeMarkers
          plan={displayPlan}
          shot={shot}
          clip={clip}
          fps={fps}
          scale={scale}
          clipWidthPx={widthPx}
          assetName={name}
          store={store}
          selectedIndex={selectedShot?.id === shot.id ? selectedKfIndex : null}
          snapEnabled={snapEnabled}
          snapTargets={snapTargets}
          onSelect={(idx) => {
            selectClipAndShot(clip.id)
            setSelectedKfIndex(idx)
          }}
          onCommitMove={(idx, nextAtS) => {
            const res = moveKeyframe(plan, shot.id, idx, nextAtS)
            if (res.ok) commitPlan(res.plan)
            else say(res.reason)
          }}
          onRemove={(idx) => {
            commitPlan(removeKeyframe(plan, shot.id, idx))
            setSelectedKfIndex(null)
          }}
        />

        {kfDropPreview?.clipId === clip.id && (
          <div className="kf-drop-guide" style={{ left: kfDropPreview.leftPx }}>
            <span>Pin keyframe at {kfDropPreview.atS.toFixed(1)}s</span>
          </div>
        )}

        {tool === "select" && (
          <>
            <span
              className="plan-handle start"
              role="slider"
              aria-label={`Trim ${shotDisplayLabel(shot)} start`}
              aria-valuenow={clip.at}
              onPointerDown={(e) => startClipTrim(e, clip, "start")}
              onPointerMove={moveClipTrim}
              onPointerUp={(e) => endClipTrim(e, true)}
              onPointerCancel={(e) => endClipTrim(e, false)}
            >
              {trimPreview?.clipId === clip.id && trimRef.current?.side === "start" && (
                <b>{timecode(trimPreview.edgeFrame, fps)}</b>
              )}
            </span>
            <span
              className="plan-handle end"
              role="slider"
              aria-label={`Trim ${shotDisplayLabel(shot)} end`}
              aria-valuenow={clip.at + clipLen}
              onPointerDown={(e) => startClipTrim(e, clip, "end")}
              onPointerMove={moveClipTrim}
              onPointerUp={(e) => endClipTrim(e, true)}
              onPointerCancel={(e) => endClipTrim(e, false)}
            >
              {trimPreview?.clipId === clip.id && trimRef.current?.side === "end" && (
                <b>{timecode(trimPreview.edgeFrame, fps)}</b>
              )}
            </span>
          </>
        )}
      </div>
    )
  }

  return (
    <div
      ref={rootEl}
      id="panel-video"
      role="tabpanel"
      aria-labelledby="tab-video"
      className="video-workspace"
    >
      {direct ? (
        <FocusFrame
          aspect={frameAspect ?? aspect}
          pixels={framePixels ?? pixels}
          fitted
          zooms
          full
          under={
            <DirectTransport
              playback={player}
              frames={take?.file && (take.file.frames || take.file.duration_ms) ? framesIn(take.file, take.file.fps ?? FPS) : 0}
              fps={take?.file.fps ?? fps}
              pinFrame={pinFrameSlot}
            />
          }
        >
          {directMedia}
        </FocusFrame>
      ) : (
        <FocusFrame
          aspect={aspect}
          pixels={pixels}
          full
          under={
            <Transport
              playback={preview}
              frames={displayPlan.frames}
              fps={fps}
              pinFrame={pinFrameSlot}
            />
          }
        >
          <div className="tl-player" style={{ aspectRatio: aspect }}>
            {isEmptyTimeline && !(displayPlan.edit_sources?.length) ? (
              <div className="tl-stage-empty">
                <p className="tl-stage-title">Ready to direct</p>
                <p className="tl-stage-sub">
                  Describe a scene below, click &amp; drag on Video to draw a shot (≤ 15 s), or plan in Chat.
                </p>
              </div>
            ) : (
              <Monitor preview={preview} layout={previewLayout} empty={false} />
            )}
          </div>
        </FocusFrame>
      )}

      <div
        className="tl canvas-control video-plan"
        aria-label="Video timeline"
        data-expanded="true"
        data-tool={tool}
        data-view={viewMode}
        data-shot-selected={selectedShot ? "true" : undefined}
        tabIndex={0}
        onKeyDown={handleKeyDown}
      >
        <div className="tl-bar" role="toolbar" aria-label="Timeline tools">
          <button
            type="button"
            className="tb primary tl-render-video"
            disabled={!canRenderVideo}
            title={renderVideoTitle}
            onClick={handleRenderVideo}
          >
            <Icon name="play" />
            {wholeVideo.label}
          </button>
          <button type="button" className="tb" onClick={() => handleAddShot()}>
            <Icon name="plus" />
            Add shot
          </button>
          <div
            className="tl-view-toggle"
            role="tablist"
            aria-label="Timeline view mode"
            onKeyDown={(e) => {
              if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
                e.preventDefault()
                const next = viewMode === "timeline" ? "causal" : "timeline"
                setViewMode(next)
                e.currentTarget.querySelector<HTMLButtonElement>(`[data-view="${next}"]`)?.focus()
              }
            }}
          >
            <button
              type="button"
              role="tab"
              data-view="timeline"
              className={`tl-view-tab${viewMode === "timeline" ? " active" : ""}`}
              aria-selected={viewMode === "timeline"}
              tabIndex={viewMode === "timeline" ? 0 : -1}
              title="Multi-track timeline view (G to toggle)"
              onClick={() => setViewMode("timeline")}
            >
              Tracks
            </button>
            <button
              type="button"
              role="tab"
              data-view="causal"
              className={`tl-view-tab${viewMode === "causal" ? " active" : ""}`}
              aria-selected={viewMode === "causal"}
              tabIndex={viewMode === "causal" ? 0 : -1}
              title="Render-order shot view (G to toggle)"
              onClick={() => setViewMode("causal")}
            >
              Causal
            </button>
          </div>
          {viewMode === "timeline" && (
            <>
              <div className="tl-tool-group" role="group" aria-label="Edit tool">
                <button
                  type="button"
                  className={`tb${tool === "select" ? " active" : ""}`}
                  aria-pressed={tool === "select"}
                  title="Select & drag clips (V)"
                  onClick={() => setTool("select")}
                >
                  Select (V)
                </button>
                <button
                  type="button"
                  className={`tb${tool === "razor" ? " active" : ""}`}
                  aria-pressed={tool === "razor"}
                  title="Razor split tool — creates linked slices of the same Shot (R)"
                  onClick={() => setTool("razor")}
                >
                  <Icon name="split" />
                  Razor (R)
                </button>
              </div>
              <button
                type="button"
                className={`tb${snapEnabled ? " active" : ""}`}
                aria-pressed={snapEnabled}
                title="Toggle magnetic snapping (N · hold Alt to bypass)"
                onClick={() => setSnapEnabled((s) => !s)}
              >
                Snap
              </button>
              <button
                type="button"
                className="tb"
                title="Split clip at playhead (S)"
                disabled={!razorSplitAtFrame(displayPlan, currentFrame)}
                onClick={handleSplitAtPlayhead}
              >
                Split (S)
              </button>
            </>
          )}
          {canTogglePlayer && (
            <div className="tl-view-toggle tl-player-toggle" role="group" aria-label="Player preview source">
              <button
                type="button"
                className={`tl-view-tab${showingTake ? " active" : ""}`}
                aria-pressed={showingTake}
                onClick={() => onInspectSource(!defaultShowTake)}
              >
                Finished video
              </button>
              <button
                type="button"
                className={`tl-view-tab${!showingTake ? " active" : ""}`}
                aria-pressed={!showingTake}
                onClick={() => onInspectSource(defaultShowTake)}
              >
                Shots
              </button>
            </div>
          )}

          {orphans.length > 0 && (
            <button
              type="button"
              className={`tb tl-orphans-toggle${orphansOpen ? " active" : ""}`}
              aria-expanded={orphansOpen}
              onClick={() => setOrphansOpen((open) => !open)}
            >
              Unused films ({orphans.length})
            </button>
          )}

          <span className="sp" />

          <span className="plan-status" aria-label="Current timecode">
            {timecode(Math.min(currentFrame, displayPlan.frames), fps)} / {timecode(displayPlan.frames, fps)}
          </span>

          {viewMode === "timeline" && (
            <div className="tl-zoom-controls" role="group" aria-label="Timeline zoom">
              <button
                type="button"
                className="tb tl-zoom-step"
                aria-label="Zoom out"
                onClick={() => {
                  const next = scale / 1.35
                  setZoom(next <= minScale * 1.02 ? null : next)
                }}
              >
                <Icon name="minus" />
              </button>
              <input
                type="range"
                className="tl-zoom-slider"
                aria-label="Timeline zoom level"
                min={minScale}
                max={MAX_PX_PER_FRAME}
                step={0.05}
                value={scale}
                onChange={(e) => {
                  const v = Number(e.target.value)
                  setZoom(v <= minScale * 1.01 ? null : v)
                }}
              />
              <button
                type="button"
                className="tb tl-zoom-step"
                aria-label="Zoom in"
                onClick={() => setZoom(Math.min(MAX_PX_PER_FRAME, scale * 1.35))}
              >
                <Icon name="plus" />
              </button>
              <button
                type="button"
                className="tb"
                title="Fit entire timeline"
                onClick={() => setZoom(null)}
              >
                Fit
              </button>
            </div>
          )}
        </div>

        {hasTimelineContent && !blockedNode && wholeVideo.refused && (
          <div className="tl-render-note" role="status">
            <span>{wholeVideo.refused}</span>
          </div>
        )}

        {orphansOpen && orphans.length > 0 && (
          <div className="tl-orphan-films canvas-control" role="region" aria-label="Unused shot films">
            <div className="tl-orphan-head">
              <strong>Films from removed shots ({orphans.length})</strong>
              <button type="button" className="iconb" aria-label="Close unused films" onClick={() => setOrphansOpen(false)}>
                ×
              </button>
            </div>
            <div className="tl-orphan-list">
              {orphans.map((film) => (
                <div key={film.id} className="tl-orphan-row">
                  {film.main?.sha256 && (
                    <span className="tl-orphan-thumb" aria-hidden>
                      <Thumb sha256={film.main.sha256} cardWidth={72} exact />
                    </span>
                  )}
                  <span className="tl-orphan-meta">
                    <strong>Film #{film.number}</strong>
                    <span>
                      {shotDisplayLabel({ id: film.shot, frames: film.frames, prompt: "" })} · {formatDurationClean(film.frames / fps)}
                    </span>
                  </span>
                  <button
                    type="button"
                    className="tb tl-orphan-del"
                    onClick={() => handleDeleteFilm(film.id)}
                  >
                    Delete
                  </button>
                </div>
              ))}
            </div>
          </div>
        )}

        <div className={`tl-tracks-pane${viewMode === "causal" ? " is-causal" : ""}`}>
        {viewMode === "causal" ? (
          <CausalGraphView
            plan={displayPlan}
            graph={graph}
            cycle={cycle}
            films={films}
            statusByShot={statusByShot}
            waitingMap={waitingMap}
            selectedShotId={selectedShot?.id ?? null}
            hoveredShotId={hoveredShotId}
            blastRadiusMode={blastRadiusMode}
            canRender={!blockedNode}
            willMake={willMake}
            onSelectShot={(shotId) => {
              selectShotOnly(shotId)
              setFocusPromptOnSelect(false)
            }}
            onHoverShot={scheduleHoverShot}
            onHoverRender={setBlastRadiusMode}
            onJumpToSlice={handleJumpToSliceFromCausal}
            onContinueShot={handleContinueShot}
            onRenderShot={handleRenderShot}
            onAddFirstShot={() => handleAddShot("", DEFAULT_SHOT_FRAMES, 0)}
            onBreakEdge={handleBreakEdge}
          />
        ) : (
        <div
          ref={scrollEl}
          className="tl-scroll tl-v2-scroll"
          onWheel={handleWheel}
        >
          <div className="tl-v2-grid" style={{ width: trackWidth + 88 }}>
            {/* Sticky 88px track headers */}
            <div className="tl-v2-headers">
              <div className="tl-v2-hdr tl-v2-hdr-ruler" style={{ height: RULER_HEIGHT }}>
                <span>Time</span>
              </div>
              <div className="tl-v2-hdr tl-v2-hdr-arcs" style={{ height: ARC_LANE_HEIGHT }}>
                <span>Links</span>
              </div>
              {laneLayout.byId.V2.visible && (
                <div className="tl-v2-hdr tl-v2-hdr-v2" style={{ height: laneLayout.byId.V2.height }}>
                  <strong>V2</strong>
                  <span>Overlay</span>
                </div>
              )}
              <div className="tl-v2-hdr tl-v2-hdr-v1" style={{ height: laneLayout.byId.V1.height }}>
                <strong>Video</strong>
              </div>
              {laneLayout.byId.edit_source.visible && (
                <div className="tl-v2-hdr tl-v2-hdr-edit" style={{ height: laneLayout.byId.edit_source.height }}>
                  <strong>Edit</strong>
                  <span>Source</span>
                </div>
              )}
              {laneLayout.byId.audio.visible && (
                <div className="tl-v2-hdr tl-v2-hdr-audio" style={{ height: laneLayout.byId.audio.height }}>
                  <strong>Audio</strong>
                </div>
              )}
            </div>

            {/* Synchronized horizontal track lanes */}
            <div
              ref={trackEl}
              className={`tl-track tl-v2-track${tool === "razor" ? " razor-cursor" : ""}`}
              style={{ width: trackWidth }}
              onPointerMove={(e) => {
                if (tool === "razor") {
                  const rect = trackEl.current?.getBoundingClientRect()
                  if (rect && scale > 0) {
                    const raw = Math.max(0, (e.clientX - rect.left) / scale)
                    const snapped = snapEnabled && !e.altKey ? findSnapFrame(raw, scale, snapTargets, 8).frame : Math.round(raw)
                    setRazorPreviewFrame(snapped)
                  }
                } else if (razorPreviewFrame !== null) {
                  setRazorPreviewFrame(null)
                }
              }}
              onPointerLeave={() => setRazorPreviewFrame(null)}
            >
              {/* 1. Ruler (30px) */}
              <div className="tl-rail" style={{ height: RULER_HEIGHT }} onPointerDown={seekAtPointer}>
                {scale > 0 && fps <= 1000 && (
                  <Ruler frames={visualFrames} scale={scale} width={trackWidth} fps={fps} from={0} to={trackWidth} />
                )}
              </div>

              {/* 2. Fixed 44px Dependency Arcs SVG Lane (exact 0px layout shift!) */}
              <DependencyArcs
                plan={displayPlan}
                width={trackWidth}
                arcs={arcs}
                cycle={cycle}
                onBreakEdge={handleBreakEdge}
                onSelectShot={handleJumpToShot}
              />

              {/* 3. V2 Cutaway (hidden when empty; auto-reveals on V2 drag or B-roll clips) */}
              {laneLayout.byId.V2.visible && (
                <div
                  className={`tl-v2-lane lane-v2${dragClip?.liftingToV2 ? " drop-highlight" : ""}`}
                  style={{ height: laneLayout.byId.V2.height }}
                  data-lane="V2"
                  onPointerDown={seekAtPointer}
                >
                  {v2Clips.length === 0 && dragClip?.liftingToV2 && (
                    <span className="tl-v2-drop-hint">Drop on V2 Overlay (plays over Video)</span>
                  )}
                  {v2Clips.map(renderClipCard)}
                </div>
              )}

              {/* 4. V1 Main Generate Lane (always visible) */}
              <div
                ref={v1RowEl}
                className="tl-v2-lane lane-v1"
                style={{ height: laneLayout.byId.V1.height }}
                data-lane="V1"
                onPointerDown={startRubberBand}
                onPointerMove={moveRubberBand}
                onPointerUp={endRubberBand}
                onPointerCancel={endRubberBand}
              >
                {v1Clips.length === 0 && !drawRange && (
                  <div className="tl-v1-empty-bar">
                    <button
                      type="button"
                      className="plan-new"
                      onPointerDown={(e) => e.stopPropagation()}
                      onClick={() => handleAddShot("", DEFAULT_SHOT_FRAMES, 0)}
                    >
                      + Add shot — or click &amp; drag to draw (≤ 15 s)
                    </button>
                  </div>
                )}

                {drawRange && (
                  <div
                    className={`tl-draw-preview${drawRange.end - drawRange.start < MIN_RECOMMENDED_SHOT_FRAMES ? " short" : ""}`}
                    style={{
                      left: (plan.shots.length === 0 && !(plan.edit_sources?.length) ? 0 : drawRange.start) * scale,
                      width: Math.max(8, (drawRange.end - drawRange.start) * scale),
                    }}
                  >
                    <span className="tl-draw-pill">
                      {formatDurationClean((drawRange.end - drawRange.start) / fps)}
                      {drawRange.end - drawRange.start < MIN_RECOMMENDED_SHOT_FRAMES ? " (5–15 s works best)" : ""}
                    </span>
                  </div>
                )}

                {v1Clips.map(renderClipCard)}

                {/* Seam continuity pills (| Hard Cut vs -> Continue) */}
                {seams.map((seam) => {
                  const prevShot = shotById(displayPlan, seam.prev.shot_id)
                  const prevLabel = prevShot ? shotDisplayLabel(prevShot) : seam.prev.shot_id
                  const nextStartKf = !seam.continuous ? startKeyframeOf(displayPlan, seam.next.shot_id) : null
                  return (
                    <button
                      key={`seam:${seam.prev.id}:${seam.next.id}`}
                      type="button"
                      className={`seam-pill${seam.continuous ? " continuous" : ""}`}
                      style={{ left: seam.at * scale }}
                      aria-pressed={seam.continuous}
                      title={
                        seam.continuous
                          ? `Continues motion from ${prevLabel} · Click for Hard Cut`
                          : nextStartKf
                            ? `Hard cut — Click to continue motion from ${prevLabel} (drops picture pinned at 0:00)`
                            : `Hard cut — independent generation. Click to continue motion from ${prevLabel}`
                      }
                      onPointerDown={(e) => e.stopPropagation()}
                      onClick={(e) => {
                        e.stopPropagation()
                        handleToggleSeam(seam.prev.id, seam.next.id)
                      }}
                    >
                      {seam.continuous ? "→" : "|"}
                    </button>
                  )
                })}
              </div>

              {/* 5. Edit Source Track (hidden when empty) */}
              {laneLayout.byId.edit_source.visible && (
                <div
                  className="tl-v2-lane lane-edit-source"
                  style={{ height: laneLayout.byId.edit_source.height }}
                  data-lane="edit_source"
                  onPointerDown={seekAtPointer}
                >
                  {(displayPlan.edit_sources ?? []).map((es) => {
                    const src = available.find((t) => digestOf(t.file) === es.sha256)
                    const len = es.out - es.in
                    const esLabel = es.source_mention || src?.name || es.id
                    const isEsSelected = selectedEditSourceId === es.id
                    const stripPlace = src
                      ? lay(
                          [
                            {
                              name: esLabel,
                              clip: es.id,
                              path: src.file.path,
                              sha256: es.sha256,
                              width: src.file.width,
                              height: src.file.height,
                              field: "video",
                              in: es.in,
                              out: es.out,
                              holds: framesIn(src.file, fps),
                            },
                          ],
                          fps,
                          scale,
                        ).placed[0]
                      : undefined
                    return (
                      <div
                        key={es.id}
                        className={`tl-edit-src-clip${isEsSelected ? " selected" : ""}`}
                        style={{ left: es.at * scale, width: Math.max(24, len * scale) }}
                        data-edit-source-id={es.id}
                        onPointerDown={(e) => {
                          if ((e.target as Element).closest("button")) return
                          e.stopPropagation()
                          selectClipAndShot(null)
                          setSelectedAudioId(null)
                          setSelectedEditSourceId(es.id)
                        }}
                        onPointerEnter={() => setEditSourceHover(es)}
                        onPointerLeave={() => setEditSourceHover((cur) => (cur?.id === es.id ? null : cur))}
                      >
                        {stripPlace && <Strip place={stripPlace} scale={scale} />}
                        <span className="tl-edit-src-label">{esLabel}</span>
                        <button
                          type="button"
                          className="tl-media-remove"
                          aria-label={`Remove source video ${esLabel}`}
                          title="Remove source video (Delete)"
                          onPointerDown={(e) => e.stopPropagation()}
                          onClick={(e) => {
                            e.stopPropagation()
                            handleRemoveEditSource(es.id)
                          }}
                        >
                          ×
                        </button>
                      </div>
                    )
                  })}
                </div>
              )}

              {/* 6. Time-Aligned Audio Track (hidden when empty) */}
              {laneLayout.byId.audio.visible && (
                <div
                  className="tl-v2-lane lane-audio"
                  style={{ height: laneLayout.byId.audio.height }}
                  data-lane="audio"
                  onPointerDown={seekAtPointer}
                >
                  {(displayPlan.audio_tracks ?? []).map((a) => {
                    const durFrames = Math.max(1, Math.round((a.out_s - a.in_s) * fps))
                    const left = a.at * scale
                    const w = Math.max(24, durFrames * scale)
                    const audioLabel = a.source_mention || a.id
                    const isAudioSelected = selectedAudioId === a.id
                    return (
                      <div
                        key={a.id}
                        className={`tl-audio-clip${isAudioSelected ? " selected" : ""}`}
                        style={{ left, width: w }}
                        data-audio-id={a.id}
                        onPointerDown={(e) => {
                          if ((e.target as Element).closest("button")) return
                          e.stopPropagation()
                          selectClipAndShot(null)
                          setSelectedEditSourceId(null)
                          setSelectedAudioId(a.id)
                        }}
                      >
                        <div className="tl-audio-wave">
                          <Thumb sha256={a.sha256} cardWidth={1024} wave exact />
                        </div>
                        <span className="tl-audio-label">{audioLabel}</span>
                        <button
                          type="button"
                          className="tl-media-remove"
                          aria-label={`Remove sound ${audioLabel}`}
                          title="Remove sound (Delete)"
                          onPointerDown={(e) => e.stopPropagation()}
                          onClick={(e) => {
                            e.stopPropagation()
                            handleRemoveAudioTrack(a.id)
                          }}
                        >
                          ×
                        </button>
                      </div>
                    )
                  })}
                  {selectedAudioSlices.map((slice) => (
                    <div
                      key={`slice:${slice.track.id}`}
                      className="tl-audio-selected-bracket"
                      style={{
                        left: slice.overlapStartFrame * scale,
                        width: Math.max(4, (slice.overlapEndFrame - slice.overlapStartFrame) * scale),
                      }}
                      title={`Selected shot audio slice: ${slice.sourceStartS.toFixed(1)}s–${slice.sourceEndS.toFixed(1)}s`}
                    />
                  ))}
                </div>
              )}

              {/* Hover alignment hairlines linking Edit Source upward to V1 */}
              {editSourceHover && (
                <>
                  <div className="tl-edit-align-line" style={{ left: editSourceHover.at * scale }} />
                  <div
                    className="tl-edit-align-line"
                    style={{ left: (editSourceHover.at + (editSourceHover.out - editSourceHover.in)) * scale }}
                  />
                </>
              )}

              {/* Snap vertical guide */}
              {snapGuideFrame !== null && (
                <div className="tl-snap-guide" style={{ left: snapGuideFrame * scale }} />
              )}

              {/* Razor blade cursor preview */}
              {tool === "razor" && razorPreviewFrame !== null && (
                <div className="tl-razor-line" style={{ left: razorPreviewFrame * scale }}>
                  <span>{timecode(razorPreviewFrame, fps)}</span>
                </div>
              )}

              <Playhead playback={playback} scale={scale} />
            </div>
          </div>
        </div>
        )}
        </div>

        {/* Fixed-bottom pane below tracks: selecting/deselecting NEVER moves V1/V2 vertically */}
        <div className="tl-bottom-pane">
        {isEmptyTimeline ? (
          <div className="timeline-quick-prompt canvas-control">
            <div className="timeline-quick-input" {...quickPastedTracker.containerProps}>
              <MentionText
                asset={name}
                place="timeline-quick-prompt"
                value={quickDraft}
                label="Describe your video or first shot"
                placeholder="Describe your video or first shot… Type < to mention characters, images, videos, or audio"
                missing={view.asset?.missing ?? []}
                thumbs={false}
                enterSubmits
                pasted={getQuickDraftPasted}
                onDraft={quickPastedTracker.onDraft}
                onSave={() => {}}
                onSubmit={() => {
                  if (quickDraft.trim()) {
                    const text = quickDraft.trim()
                    store.setDirectorDraft(name, "", [])
                    handleAddShot(text, DEFAULT_SHOT_FRAMES, 0)
                  }
                }}
              />
            </div>
            <div className="timeline-quick-actions">
              <button
                type="button"
                className="tb"
                onClick={() => store.setFocusTab(name, "chat")}
              >
                Plan in Chat →
              </button>
              <button
                type="button"
                className="tb primary"
                onClick={() => {
                  const text = quickDraft.trim()
                  if (text) store.setDirectorDraft(name, "", [])
                  handleAddShot(text, DEFAULT_SHOT_FRAMES, 0)
                }}
              >
                Create shot
              </button>
            </div>
          </div>
        ) : selectedShot ? (
          <ShotInspector
            key={selectedShot.id}
            plan={displayPlan}
            shot={selectedShot}
            clip={selectedClip}
            films={films}
            assetName={name}
            store={store}
            graph={graph}
            status={statusByShot.get(selectedShot.id) ?? "draft"}
            waitingOn={waitingMap.get(selectedShot.id) ?? []}
            canRender={!blockedNode}
            willMake={willMake}
            currentFrame={currentFrame}
            focusPrompt={focusPromptOnSelect}
            missingMentions={missingMentions}
            selectedKfIndex={selectedKfIndex}
            onSelectKf={setSelectedKfIndex}
            onPromptDraft={(prompt) => {
              commitPlan(
                {
                  ...plan,
                  shots: plan.shots.map((s) => (s.id === selectedShot.id ? { ...s, prompt } : s)),
                },
                true,
              )
            }}
            onPromptSave={() => void store.save(name)}
            onRenameLabel={(label) => {
              commitPlan({
                ...plan,
                shots: plan.shots.map((s) => (s.id === selectedShot.id ? { ...s, label } : s)),
              })
            }}
            onSelectSlice={(clipId) => {
              selectClipAndShot(clipId)
              setFocusPromptOnSelect(false)
              const c = clipById(plan, clipId)
              if (c) {
                setViewMode("timeline")
                playback.seek(c.at)
              }
            }}
            onMakeIndependent={handleMakeIndependent}
            onToggleSeam={handleToggleSeam}
            onClearContinueFrom={(shotId) => {
              commitPlan({
                ...plan,
                shots: plan.shots.map((s) => (s.id === shotId ? { ...s, continue_from: null } : s)),
              })
            }}
            onAddRef={(ref) => commitPlan(addShotRef(plan, selectedShot.id, ref))}
            onRemoveRef={(idx) => commitPlan(removeShotRef(plan, selectedShot.id, idx))}
            onUpdateRefSelector={(idx, selector) => handleUpdateRefSelector(selectedShot.id, idx, selector)}
            onSwapRefWithPicture={(idx, pictureMention) => handleSwapRefWithPicture(selectedShot.id, idx, pictureMention)}
            refSaving={refSaveCount > 0}
            onPinKeyframeImage={(imageMention, atS) => handlePinImageKeyframe(selectedShot.id, imageMention, atS)}
            onUpdateKeyframeTime={(idx, atS) => {
              const res = moveKeyframe(plan, selectedShot.id, idx, atS)
              if (res.ok) commitPlan(res.plan)
              else say(res.reason)
            }}
            onRemoveKeyframe={(idx) => {
              commitPlan(removeKeyframe(plan, selectedShot.id, idx))
              setSelectedKfIndex(null)
            }}
            onJumpToShotFrame={handleJumpToShotFrame}
            onJumpToShot={handleJumpToShot}
            onRenderShot={handleRenderShot}
            onHoverRender={setBlastRadiusMode}
            onChooseFilm={handleChooseFilm}
            onDeleteFilm={handleDeleteFilm}
            onDeleteClip={(clipId) => {
              if (commitPlan(removeClip(plan, clipId))) selectClipAndShot(null)
            }}
            onDeleteShot={(shotId) => {
              if (commitPlan(removeShot(plan, shotId))) selectShotOnly(null)
            }}
            onClose={() => selectClipAndShot(null)}
          />
        ) : (
          <div className="timeline-idle-footer">
            <span>
              {displayPlan.shots.length} {displayPlan.shots.length === 1 ? "shot" : "shots"} · Click any {viewMode === "causal" ? "shot card" : "clip"} to edit its script, references, and keyframes · Press <code>G</code> for {viewMode === "causal" ? "Tracks" : "Causal"} view{viewMode === "timeline" ? <> · Press <code>R</code> for Razor or <code>S</code> to split at playhead</> : null}.
            </span>
          </div>
        )}
        </div>
      </div>
    </div>
  )
}

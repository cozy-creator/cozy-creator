import { hashKey, type Query, useQuery, useQueryClient } from "@tanstack/react-query"
import { Board } from "./board/Board"
import { shouldRecoverViewport, type Viewport } from "./board/Camera"
import { BoardProvider, useBoard, useCameraValue, useNodesValue } from "./board/context"
import { type ChangeEvent, type DragEvent, lazy, memo, type MouseEvent as ReactMouseEvent, Suspense, useCallback, useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore } from "react"
import { createPortal } from "react-dom"
import { useMatch, useNavigate, useSearchParams } from "react-router-dom"
import { ApiError } from "../api/client"
import { lost } from "../api/outbox"
import { isProjectRetired } from "../api/transport"
import { canvasQuery, machinesQuery, projectQuery, projectViewQuery, toolsQuery } from "../api/queries"
import { Unopened, useGone, useTo } from "../app/project"
import { useConnection } from "../app/Connection"
import { loadSelection, loadToolsShut, loadViewport, saveSelection, saveToolsShut, saveViewport } from "../app/view"
import type { Canvas, Opened, ProjectViewPatch } from "../api/calcifer"
import type { Project } from "../types"
import { type Ask, asked, giveUp } from "../app/making"
import { say } from "../ui/notes"
import { useSignal } from "../ui/signal"
import { AssetMenu } from "./AssetMenu"
import { CARD_WIDTH, CanvasStore, placingOf, type ElementNode } from "./CanvasStore"
import { CanvasStoreProvider, useCanvasStore, useElement } from "./context"
import { carriedAt, LET_GO, type Load, type LetGo } from "./carry"
import { boxAt, carriedOver, letGo } from "./checkpoints"
import { TEXT_TOOL } from "./controls"
import { copyBoxes, copyOf, middleOf, ownCopy } from "./copy"
import { focusedAssetPath, isFocusedRenameShortcut } from "./focusedRename"
import { HistoryControls } from "./HistoryControls"
import type { Box } from "./graph"
import { Placer } from "./place"
import { leadsTo } from "./RunFace"
import { Dots, Sheet } from "./Sheet"
import { aspectOf, bandOf, bodyBox, HEAD, madeHere, shownOf, takingOf, viewedFailedVersion } from "./shown"
import { isControl, pressBeganOutside } from "../ui/press"
import { ToolPanel } from "./ToolPanel"
import { keys, stepZoom, ZOOMS, ZoomControl, type ZoomItem } from "./ZoomControl"

const Stage = lazy(() => import("./board/Stage").then((m) => ({ default: m.Stage })))
const FocusedViewport = lazy(() => import("./FocusedViewport").then((m) => ({ default: m.FocusedViewport })))
const CompareTakes = lazy(() => import("./CompareTakes").then((m) => ({ default: m.CompareTakes })))

let prefetchedOverlays = false
/** Warm Focus and Compare chunks during idle time after the first canvas frame so first open doesn't wait (cl-1399 WL-1). */
function prefetchOverlays() {
  if (prefetchedOverlays) return
  prefetchedOverlays = true
  const load = () => {
    void import("./FocusedViewport")
    void import("./CompareTakes")
  }
  const idle = window.requestIdleCallback ?? ((run: () => void) => setTimeout(run, 1))
  idle(load)
}

const selectProjectTools = (state: Project) =>
  [...new Set(state.assets.map(({ tool }) => tool).filter((tool): tool is string => Boolean(tool) && !madeHere(tool!)))].sort()
const selectCanvasMachines = (state: Project) => ({ machines: state.machines ?? [], assets: null as Project["assets"] | null })
const selectCanvasCompare = (state: Project) => ({ machines: state.machines ?? [], assets: state.assets as Project["assets"] | null })

/** The room left on the canvas by what floats over it: the tools at the left, the top bar, and the zoom control in the bottom corner. */
const clearOf = () => ({
  left: (document.querySelector(".tools")?.getBoundingClientRect().right ?? 0) + 24,
  top: (document.querySelector(".top")?.getBoundingClientRect().bottom ?? 0) + 12,
  right: 24,
  bottom: Math.max(24, innerHeight - (document.querySelector(".zoom")?.getBoundingClientRect().top ?? innerHeight) + 12),
})
/** A fit, clear of what floats over the canvas. */
const fitOver = () => {
  const { left, top, right, bottom } = clearOf()
  return { maxZoom: 1, padding: { top, right, bottom, left } }
}

const [MIN_ZOOM, MAX_ZOOM] = [ZOOMS[0], ZOOMS[ZOOMS.length - 1]]
/** How long a canvas camera action, including entering or leaving Focus, takes. */
const HERE_MS = 260
/** Entering or leaving Focus: the camera's move and the other boxes' fade with it (cl-1198), at once for a reader who asks for less motion. */
const focusMs = () => (matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : HERE_MS)

/** The same view, to a pixel. */
const sameView = (a: Viewport, b: Viewport) => Math.abs(a.x - b.x) < 0.5 && Math.abs(a.y - b.y) < 0.5 && Math.abs(a.zoom - b.zoom) < 0.0005

type Pointing = ReactMouseEvent | MouseEvent | TouchEvent
const pointOf = (event: Pointing) => ("clientX" in event ? event : event.changedTouches[0])
const altHeld = (event: Pointing) => event.altKey

const ACCEPT = "image/*,video/*,audio/*"
const hasFiles = (event: DragEvent) => event.dataTransfer.types.includes("Files")
const typing = (target: EventTarget | null) =>
  target instanceof HTMLElement && (target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName))
/** A field with words in it, which keeps its own undo. */
const words = (target: EventTarget | null) =>
  target instanceof HTMLElement && (target.isContentEditable || target.tagName === "TEXTAREA" || (target instanceof HTMLInputElement && ["text", "search", "url", "email", "number", "password", "tel"].includes(target.type)))

/** Project state and rows into the store; nothing here renders. */
function ProjectSync({ id }: { id: string }) {
  const { client, stream, bridge } = useConnection()
  const store = useCanvasStore()
  // Its folder gone, nothing of it is read again (cl-980).
  const gone = useGone(id)
  const { data: projectTools, error: stateError } = useQuery({
    ...projectQuery(client, stream, id),
    enabled: !gone,
    select: selectProjectTools,
  })
  const { error: canvasError } = useQuery({ ...canvasQuery(client, stream, id), enabled: !gone })
  const asked = useRef(new Set<string>())
  const queries = useQueryClient()

  const tools = useSignal(store.tools)
  // Each read reaches the store as it lands, not a task and a render of the page later: React Query tells React in a timer of its own, and
  // the canvas's first frame of a project waited behind that render (cl-1018, ~45 ms on a software runner).
  useEffect(() => {
    const cache = queries.getQueryCache()
    const read = hashKey(projectQuery(client, stream, id).queryKey), placed = hashKey(canvasQuery(client, stream, id).queryKey)
    const taken = new Map<string, unknown>()
    const take = (query: Query) => {
      const data = query.state.data
      if (!data || taken.get(query.queryHash) === data || (query.queryHash !== read && query.queryHash !== placed)) return
      taken.set(query.queryHash, data)
      try {
        if (query.queryHash === read) store.applyState(data as Project)
        else { const { cards, began, seq } = data as Canvas & { began: number }; store.applyCanvas(cards, began, seq) }
      } catch (error) { reportError(error) }
    }
    for (const hash of [read, placed]) { const query = cache.get(hash); if (query) take(query) }
    return cache.subscribe((event) => { if (event.type === "updated" && event.action.type === "success") take(event.query) })
  }, [queries, store, client, stream, id])
  useEffect(() => {
    // The project's list holds every tool its boxes name (Calcifer, `GET /v1/tools?project=`): one its boxes name now that it lacks reads the
    // list once more, for all of them. Before the list has come that would be all of them, and a first read under way can't be asked again.
    // Text is there from the start, so the list has come when there's more.
    if (tools.size < 2) return
    const lacking = (projectTools ?? []).filter((tool) => !tools.has(tool)).join(" ")
    if (!lacking || asked.current.has(lacking)) return
    asked.current.add(lacking)
    void queries.invalidateQueries({ queryKey: ["tools"] })
  }, [queries, projectTools, tools])
  // Gone (its folder deleted, say): said on the canvas (`Unread`) as anything else that stops it being read is, and the page stays where it is
  // (cl-980: sent to `/`, the tabs sent it back, forever). Its tab goes from the list.
  useEffect(() => {
    if (stateError instanceof ApiError && stateError.status === 404) void queries.invalidateQueries({ queryKey: ["projects"] })
  }, [stateError, queries])
  useEffect(() => {
    if (canvasError && !lost(canvasError) && !isProjectRetired(canvasError)) say("Couldn't load where the boxes are", canvasError)
  }, [canvasError])
  useEffect(() => {
    const controller = new AbortController()
    const readHistory = () => void stream.whenShown(id, controller.signal).then(() => store.history.read(), () => {})
    readHistory()
    const unsubscribe = stream.subscribe((event) => {
      if (event.type === "canvas" && event.id === id) store.applyRows(event.cards, event.seq)
      if (event.type === "history" && event.id === id) store.history.read()
      if (event.type === "ahead.updated" && event.project === id) store.applyAhead(event.ahead)
      if (event.type === "resync" || event.type === "hello") {
        store.fellBehind()
        readHistory()
      }
    })
    return () => { controller.abort(); unsubscribe() }
  }, [stream, store, id])
  useEffect(() => bridge.onRun((run) => store.applyRun(run)), [bridge, store])
  useEffect(() => {
    return store.bindPorts({
      readAgain: (names, fresh) => bridge.readAgain(id, names, fresh),
      forget: (names) => bridge.forget(id, names),
      forgotten: (names) => bridge.forgotten(id, names),
      readWhole: () => bridge.changed(id, {}),
    })
  }, [bridge, store, id])
  return null
}

/**
 * What the page asks before a render, not where it goes: Calcifer places it, as a `cozy run` naming no machine (cl-894). That is the
 * project's machines (`cozy machine use`, cl-873; Render here in the machines panel, cl-887), else every machine a run would go to
 * (`MachineList::render_set`): each rental of the account up or on its way, another computer's that's up, and this one, stopped or not,
 * which starts when used. With none, the page asks for one; with this computer alone, it asks first whether it would do the render poorly.
 */
function useMachines(store: CanvasStore, pinned: string[]) {
  const { client, status } = useConnection()
  const { data, isPending } = useQuery(machinesQuery(client))
  const listed = data?.machines ?? []
  // A chosen machine that ended leaves the project's machines at once; one that's ending takes nothing now (cl-920).
  const alive = pinned.filter((name) => name === "local" || listed.some((machine) => machine.name === name && (machine.state === "ready" || machine.state === "booting")))
  // A test pod, a rental whose GPU memory is capped, runs only what names it.
  const capped = (machine: (typeof listed)[number]) => (machine.status?.gpus ?? []).some((gpu) => (gpu.memory_limit_bytes ?? 0) > 0)
  // One still booting takes what's sent to it, which waits for it there.
  const rented = listed.filter((machine) => machine.kind === "rental" && (machine.state === "ready" || machine.state === "booting") && !capped(machine))
  const up = listed.filter((machine) => machine.kind !== "rental" && machine.kind !== "local" && machine.state === "ready" && !machine.unreachable)
  const automatic = [...rented, ...up].map((machine) => machine.name).concat(status.local_usable ? ["local"] : [])
  const names = alive.length ? alive : automatic
  const key = names.join()
  // biome-ignore lint/correctness/useExhaustiveDependencies: the names, as text
  useEffect(() => {
    const unbind = store.bindPorts({ machines: () => names })
    store.machineSet.set(key)
    if (names.length) store.machineUp()
    return unbind
  }, [store, key])
  return isPending ? null : names
}

/** A project this Calcifer can't read: why, and what to do, where its boxes would be. */
function Unread({ error, gone }: { error?: unknown; gone?: string }) {
  return (
    <div className="unread" role="alert">
      <Unopened error={error} gone={gone} />
    </div>
  )
}

/** The box the address names is the one worked on, however the page got there. Gone from under it, by anyone, there's nothing to look at. */
function Addressed({
  name,
  enter,
  leave,
  pendingRenameTo,
}: {
  name: string
  enter: (name: string) => void
  leave: () => void
  pendingRenameTo: { current: string | null }
}) {
  const store = useCanvasStore()
  const there = Boolean(useElement(name))
  const names = useSignal(store.names)
  // biome-ignore lint/correctness/useExhaustiveDependencies: names tells it the project has been read
  useEffect(() => {
    if (there) {
      if (pendingRenameTo.current === name) pendingRenameTo.current = null
      enter(name)
    } else if (store.hasRead) {
      // Wait only while an active in-Focus rename just navigated to `pendingRenameTo.current`.
      const pendingTo = pendingRenameTo.current
      if (pendingTo && store.focusedName.get() === pendingTo && Boolean(store.get(pendingTo))) return
      leave()
    }
  }, [there, name, names, store, enter, leave, pendingRenameTo])
  return null
}

/** The zoom control, drawn again only as the zoom changes: a pan changes nothing here. */
function Zoom({ zoomBy, items }: { zoomBy: (by: 1 | -1) => void; items: () => ZoomItem[] }) {
  const zoom = useCameraValue((view) => view.zoom)
  return <ZoomControl zoom={zoom} zoomIn={() => zoomBy(1)} zoomOut={() => zoomBy(-1)} items={items} />
}

/** Floating pill shown only when the project has cards and none intersect the visible canvas. */
function BackToContent({ onFit }: { onFit: () => void }) {
  const board = useBoard()
  const subscribe = useCallback(
    (listener: () => void) => {
      const stopCam = board.camera.subscribeCamera(listener)
      const stopDrawn = board.camera.subscribeDrawn(listener)
      const stopNodes = board.subscribeNodes(() => listener())
      addEventListener("resize", listener)
      return () => {
        stopCam()
        stopDrawn()
        stopNodes()
        removeEventListener("resize", listener)
      }
    },
    [board],
  )
  const offscreen = useSyncExternalStore(subscribe, () => {
    const nodes = board.getNodes()
    if (!nodes.length) return false
    const rect = board.camera.getRect()
    if (!rect || rect.width <= 0 || rect.height <= 0) return false
    const view = board.camera.getViewport()
    if (!Number.isFinite(view.x) || !Number.isFinite(view.y) || !(view.zoom > 0)) return false
    const padding = fitOver().padding
    const room = (value = 0) => Math.max(0, Number.isFinite(value) ? value : 0)
    const left = room(padding.left)
    const top = room(padding.top)
    const right = Math.max(left + 1, rect.width - room(padding.right))
    const bottom = Math.max(top + 1, rect.height - room(padding.bottom))
    const x = (left - view.x) / view.zoom
    const y = (top - view.y) / view.zoom
    return !board.hasNodeIn({ x, y, w: (right - left) / view.zoom, h: (bottom - top) / view.zoom })
  })
  if (!offscreen) return null
  return (
    <button type="button" className="back-to-content" onClick={onFit}>
      Back to content
    </button>
  )
}

/** One line, and it does what it says when clicked too. At `/`, with no project open, what to do instead (cl-980). */
function Empty({ choose }: { choose: () => void }) {
  const store = useCanvasStore()
  useSignal(store.names)
  const empty = useNodesValue((nodes) => nodes.length === 0)
  const home = useMatch({ path: "/", end: true })
  const making = useSignal(asked)
  if (!empty || (store.projectId && !store.hasRead) || !store.empty) return null
  if (home && !store.projectId) return making ? null : <div className="empty-canvas"><p className="home-line">No project is open. Pick one above, or press + to start one.</p></div>
  return (
    <div className="empty-canvas">
      <button type="button" onClick={choose}>
        Drop a file here
      </button>
    </div>
  )
}

type CanvasProps = {
  projectId: string | null
  active: boolean
  history: HTMLElement | null
  onAdopt: (id: string, code: string) => void
}

const Canvas = memo(function Canvas({ projectId, active, history, onAdopt }: CanvasProps) {
  const connection = useConnection()
  const flow = useBoard()
  const navigate = useNavigate()
  const to = useTo()
  const { client, stream, bridge, outbox, canvases, keepCanvas } = connection
  const [saved] = useState(() => loadViewport(projectId))
  // One per project for as long as the tab is open (bounded by LRU in Connection): a tab gone to and back finds what it showed, and what's still waiting for Calcifer shows as done.
  // One a code reload left is another class's, and is made again.
  const [store] = useState(() => {
    const kept = projectId ? canvases.get(projectId) : undefined
    if (kept instanceof CanvasStore && kept.active) return kept
    const made: CanvasStore = new CanvasStore(client, outbox.scoped(() => made.projectId, projectId), projectId, loadSelection(projectId))
    return made
  })
  const keepView = useCallback((patch: ProjectViewPatch) => {
    const id = store.projectId
    if (!id) return
    outbox.add({
      project: id,
      // Each field of it replaces what's saved: only the latest of a field goes.
      view: `${id} ${Object.keys(patch).sort().join(",")}`,
      send: (once, action) => client.patchProjectView(id, patch, { once, action }),
      refused: (error) => {
        if (!(error instanceof ApiError && error.body.code === "project_locked")) say("Couldn't save the canvas view", error)
      },
    })
  }, [client, outbox, store])
  const keepViewport = useCallback((id: string, viewport: Viewport) => {
    if (saveViewport(id, viewport)) keepView({ viewport })
  }, [keepView])
  const focusedName = useSignal(store.focusedName)
  useSignal(store.servedRevision)
  const servedBoxName = focusedName ? store.servedName(focusedName) : null
  const sentFocus = useRef<{ id: string; name: string } | null>(null)
  const focusSeq = useRef(0)
  const focusAbort = useRef<AbortController | null>(null)
  const focusChain = useRef<Promise<void>>(Promise.resolve())
  // Tell Calcifer which box is focused (or none), so predictive prefetch warms only that box's model.
  useEffect(() => {
    const id = projectId ?? store.projectId
    const target = id && active ? servedBoxName : null
    const prev = sentFocus.current
    const clearPrev = prev && (prev.id !== id || prev.name !== target) && (prev.id !== id || !target) ? prev.id : null
    const setNext = id && target && (prev?.id !== id || prev?.name !== target) ? { id, name: target } : null
    if (!clearPrev && !setNext) return
    sentFocus.current = setNext
    const seq = ++focusSeq.current
    focusAbort.current?.abort()
    const controller = new AbortController()
    focusAbort.current = controller
    focusChain.current = focusChain.current.then(async () => {
      if (focusSeq.current !== seq) return
      if (clearPrev) await client.focus(clearPrev, null, controller.signal).catch(() => {})
      if (focusSeq.current !== seq) return
      if (setNext) await client.focus(setNext.id, setNext.name, controller.signal).catch(() => {})
    })
  }, [client, store, projectId, active, servedBoxName])
  useEffect(() => () => {
    const prev = sentFocus.current
    focusSeq.current++
    focusAbort.current?.abort()
    focusAbort.current = null
    if (prev) {
      sentFocus.current = null
      void focusChain.current.then(() => client.focus(prev.id, null).catch(() => {}))
    }
  }, [client])
  // A canvas's first box makes its project: kept from then on (LRU-bounded in Connection).
  useEffect(() => {
    if (store.projectId) keepCanvas(store.projectId, store)
  }, [keepCanvas, store, projectId])
  const adopt = useRef(onAdopt)
  adopt.current = onAdopt
  // A first drop asks for its project in place, as the strip's + does (`making`), and waits for it.
  const creating = useRef<Ask | null>(null)
  const [placer] = useState(() => new Placer(store, client, {
    adopt: (id, code) => adopt.current(id, code),
    create: () => new Promise<Opened>((resolve, reject) => {
      giveUp()
      const ask: Ask = { by: "drop", resolve, reject }
      creating.current = ask
      asked.set(ask)
    }),
  }))
  useEffect(() => () => { if (creating.current && asked.get() === creating.current) giveUp() }, [])
  const [openedOn] = useState(projectId)
  const [veil, setVeil] = useState(false)
  const [shut, setShut] = useState(loadToolsShut)
  const opened = useMatch("/p/:code/nodes/:name")?.params.name
  const openedNow = useRef(opened)
  openedNow.current = opened
  const stage = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    if (active) return
    // Keep draft/import owners alive under the cover, while closing any mention
    // popup portaled outside its hidden DOM subtree. Shell pauses covered media.
    if (document.activeElement instanceof HTMLElement && stage.current?.contains(document.activeElement)) document.activeElement.blur()
  }, [active, store, flow])
  const toolsBeforeFocus = useRef<boolean | null>(null)
  const shutNow = useRef(shut)
  shutNow.current = shut
  const focusTravel = useRef<{ owner: NonNullable<CanvasStore["inPlace"]>; body: Box; started?: boolean } | null>(null)
  const focusFallback = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  useEffect(() => () => clearTimeout(focusFallback.current), [])
  const transition = useRef(0)
  /** The canvas as it was before this visit to Focus: kept from its first box through every other opened from it, until the canvas is back there (cl-955). */
  const visit = useRef<Viewport | null>(null)
  /** On its way back from Focus: the canvas takes no hand until it's there, so a wheel still gliding can't stop it at the box's zoom. */
  const [homing, setHomingState] = useState(false)
  /** The stage says `data-moving` while its camera moves: a glide asked for, a hand's pan or zoom, the way back from Focus. On the element, not in
   *  state, so a pan renders nothing. What a test waits out. */
  const motion = useRef({ glides: 0, hand: false, homing: false })
  const showMotion = useCallback(() => {
    const { glides, hand, homing } = motion.current
    stage.current?.toggleAttribute("data-moving", glides > 0 || hand || homing)
  }, [])
  const setHoming = useCallback((on: boolean) => {
    motion.current.homing = on
    showMotion()
    setHomingState(on)
  }, [showMotion])
  /** A camera move asked for: moving from now until it ends, landed or stopped on the way (the Camera says either). */
  const glide = useCallback((move: Promise<boolean>, then?: () => void) => {
    motion.current.glides += 1
    showMotion()
    const ended = () => {
      motion.current.glides -= 1
      showMotion()
      then?.()
    }
    void move.then(ended, ended)
  }, [showMotion])
  const closingAddress = useRef<string | null>(null)
  const pendingRenameTo = useRef<string | null>(null)
  const enterFocus = useCallback(
    (room: { x: number; y: number; width: number; height: number } | null) => {
      const travel = focusTravel.current
      if (!travel || travel.started || store.inPlace !== travel.owner || !store.focusEntering.get()) return
      const pane = stage.current?.querySelector(".canvas-root")?.getBoundingClientRect()
      const others = (ms: number) => flow.fade.hide(store.idOf(travel.owner.name) ?? flow.byName(travel.owner.name)?.id ?? null, ms)
      // No room to draw in on: Focus shows where it is, never held hidden.
      if (!room || room.width <= 0 || room.height <= 0 || !pane) {
        clearTimeout(focusFallback.current)
        focusFallback.current = undefined
        others(0)
        store.focusEntering.set(false)
        return
      }
      travel.started = true
      const token = transition.current
      const { body } = travel
      const zoom = Math.min(room.width / body.w, room.height / body.h)
      const viewport = {
        x: room.x - pane.left + (room.width - body.w * zoom) / 2 - body.x * zoom,
        y: room.y - pane.top + (room.height - body.h * zoom) / 2 - body.y * zoom,
        zoom,
      }
      let done = false
      const arrived = () => {
        if (done) return
        done = true
        clearTimeout(focusFallback.current)
        focusFallback.current = undefined
        if (transition.current !== token || focusTravel.current !== travel || store.inPlace !== travel.owner) return
        if (!sameView(flow.getViewport(), viewport)) void flow.setViewport(viewport, { clamp: false })
        store.focusEntering.set(false)
      }
      // Focus shows as the move ends, landed or cut short on the way (a wheel, a key, another move): the Camera says either. The other boxes
      // fade out as it moves (Paul, 11-17), each from where it is.
      const ms = focusMs()
      others(ms)
      clearTimeout(focusFallback.current)
      focusFallback.current = setTimeout(arrived, ms + 150)
      glide(flow.setViewport(viewport, { duration: ms, clamp: false }), arrived)
    },
    [store, flow, glide],
  )
  /** Focus one asset while preserving Wander's camera and palette state. */
  const writeHere = useCallback(
    (name: string, options?: { immediate?: boolean }) => {
      closingAddress.current = null
      if (store.inPlace?.name === name) return
      const view = store.get(name)
      if (!view?.asset || placingOf(view) || view.ui.draftName !== undefined) return
      // Once a visit, at its first box: one opened from another, or again on the way back, keeps it.
      visit.current ??= flow.getViewport()
      store.restZoom = visit.current.zoom
      transition.current += 1
      clearTimeout(focusFallback.current)
      focusFallback.current = undefined
      setHoming(false)
      if (store.inPlace) {
        store.snapshotActiveDraft(store.inPlace.name)
        void store.save(store.inPlace.name)
        store.patchUi(store.inPlace.name, { here: undefined, hereWords: undefined })
      }
      const owner = { name }
      store.inPlace = owner
      store.view(name)
      const activeTakes = takingOf(view)
      const inFlight = activeTakes.length > 0 || Boolean(view.asset.making?.length)
      const hasRendered = Boolean(view.asset.prefixes?.some((version) => !version.failure) || view.asset.sha256)
      const words = !hasRendered && !inFlight
      if (words) {
        store.focusing = name
        store.ensureDraftForLive(name)
      } else {
        store.prefetchVersionInputs(name)
      }
      store.patchUi(name, { here: true, hereWords: words || undefined })
      if (!words && !hasRendered && activeTakes.length > 0) {
        store.watchTake(name, activeTakes[activeTakes.length - 1].id, false, true)
      }
      if (store.writeOnOpen === name) {
        const opened = store.get(name) ?? view
        const number = shownOf(opened)?.number
        if (number !== undefined) store.editFrom(name, number)
        else store.openDraft(name)
      }
      store.writeOnOpen = null
      const nextView = store.get(name) ?? view
      const pose = store.poseOf(name)
      const frame = !options?.immediate && pose ? bodyBox(nextView, pose) : null
      focusTravel.current = frame ? { owner, body: { x: frame.x, y: frame.y + HEAD, w: frame.w, h: frame.w / aspectOf(nextView) } } : null
      if (toolsBeforeFocus.current === null) toolsBeforeFocus.current = shutNow.current
      setShut(true)
      store.focusEntering.set(Boolean(focusTravel.current))
      store.focusedName.set(name)
      // Nowhere to move to: the other boxes go with no move.
      if (!focusTravel.current) flow.fade.hide(store.idOf(name) ?? flow.byName(name)?.id ?? null, 0)
    },
    [store, flow, setHoming],
  )
  const openHere = useCallback(
    (name: string) => {
      const view = store.get(name)
      if (!view?.asset || placingOf(view) || view.ui.draftName !== undefined) return
      writeHere(name)
      navigate(to(focusedAssetPath(name)))
    },
    [store, writeHere, navigate, to],
  )
  const stopWriting = useCallback(() => {
    const held = store.inPlace
    const palette = toolsBeforeFocus.current
    // Nothing open: a return already on its way goes on as it was.
    if (!held && !store.focusedName.get() && palette === null) return
    const back = visit.current
    const token = ++transition.current
    clearTimeout(focusFallback.current)
    focusFallback.current = undefined
    toolsBeforeFocus.current = null
    focusTravel.current = null
    store.inPlace = null
    if (held) {
      store.snapshotActiveDraft(held.name)
      void store.save(held.name)
      store.patchUi(held.name, { here: undefined, hereWords: undefined })
      store.view(held.name)
    }
    store.focusEntering.set(false)
    store.focusedName.set(null)
    if (palette !== null) setShut(palette)
    // The other boxes come back as the canvas moves back, each from where it is.
    const ms = back ? focusMs() : 0
    flow.fade.show(ms)
    if (!back) {
      store.restZoom = null
      return
    }
    setHoming(true)
    if (store.projectId) saveViewport(store.projectId, back)
    // Exactly where it was, however the way back went: a glide stopped on the way is put there. A trackpad's wheel still going is the
    // Stage's to hold until it pauses (cl-955).
    const home = () => {
      if (transition.current !== token) return
      if (!sameView(flow.getViewport(), back)) void flow.setViewport(back)
      visit.current = null
      store.restZoom = null
      setHoming(false)
    }
    glide(flow.setViewport(back, { duration: ms }), home)
  }, [store, flow, setHoming, glide])
  const leaveHere = useCallback(() => {
    const name = store.inPlace?.name ?? store.focusedName.get()
    if (!name) return
    closingAddress.current = name
    pendingRenameTo.current = null
    stopWriting()
    navigate(to())
  }, [store, navigate, stopWriting, to])
  const hereRenamed = useCallback(
    (name: string) => {
      pendingRenameTo.current = name
      navigate(to(focusedAssetPath(name)), { replace: true })
    },
    [navigate, to],
  )
  useEffect(() => {
    if (store.focusedName.get() === null && toolsBeforeFocus.current !== null) stopWriting()
  }, [store, focusedName, stopWriting])
  const enterAddressed = useCallback((name: string) => {
    const current = openedNow.current
    if (!current || current !== name || closingAddress.current === name) return
    writeHere(name)
  }, [writeHere])
  // The address says which box is being worked on, so a reload or Back finds it, and anything else leaves it.
  useEffect(() => {
    const current = openedNow.current
    if (!current || current !== closingAddress.current) closingAddress.current = null
    if (!current) stopWriting()
  }, [opened, stopWriting])
  const picker = useRef<HTMLInputElement>(null)
  const settling = useRef<ReturnType<typeof setTimeout>>(undefined)
  const pointer = useRef<{ x: number; y: number } | null>(null)
  // What can't be read says so on the canvas, and everything around it still works. One already read stays while Calcifer's away.
  const gone = useGone(projectId)
  const [query] = useSearchParams()
  const wantsCompare = query.has("compare")
  const { data: read, error } = useQuery({
    ...projectQuery(client, stream, projectId ?? ""),
    enabled: Boolean(projectId) && !gone,
    select: wantsCompare ? selectCanvasCompare : selectCanvasMachines,
  })
  useMachines(store, read?.machines ?? [])
  const unread = gone ? { gone } : error && !isProjectRetired(error) && !(read && lost(error)) ? { error } : null
  const readable = unread ? null : projectId
  const comparing = Boolean(active && readable && read && wantsCompare)
  const { data: listed } = useQuery(toolsQuery(client, "", readable))

  useEffect(() => {
    // A project opened here for the first time is fitted, once. Either way the viewport is kept, so a reload finds it.
    // A project with no rows has nothing to fit at its first read: its first placing is what to look at.
    let fitted = false
    const fitOnce = async () => {
      if (fitted || !store.projectId || store.focusedName.get() || openedNow.current) return
      const nodes = flow.getNodes()
      if (saved) {
        if (!nodes.length) {
          if (store.hasRead) fitted = true
          return
        }
        const rect = flow.getRect()
        if (!rect || rect.width <= 0 || rect.height <= 0) return
        if (!shouldRecoverViewport({
          viewport: flow.getViewport(),
          bounds: nodes.map((node) => node.bounds),
          rectWidth: rect.width,
          rectHeight: rect.height,
          padding: fitOver().padding,
        })) {
          fitted = true
          return
        }
      }
      if (openedOn && !await flow.fitView(fitOver())) return
      fitted = true
      keepViewport(store.projectId, flow.getViewport())
    }
    const unbindPorts = store.bindPorts({
      onFirstRead: async () => {
        if (flow.getNodes().length || !store.projectId) return fitOnce()
      },
      onPlaced: fitOnce,
      askMachine: () => navigate(to("machines")),
      showWaited: (machine, on) => navigate(to(leadsTo({ machine, on }))),
      rent: (pick) => {
        const chosen = pick ? `?${new URLSearchParams({ rent: pick.sku, gpus: String(pick.gpus) })}` : ""
        navigate(`${to("machines")}${chosen}`)
      },
    })
    const stopDrawn = flow.subscribeDrawn(() => {
      if (flow.hasDrawn) {
        prefetchOverlays()
        void fitOnce()
      }
    })
    store.attach(flow)
    return () => { unbindPorts(); stopDrawn(); store.detach() }
  }, [store, flow, saved, openedOn, bridge, navigate, to, keepView, keepViewport])

  /** Where the last zoom of the buttons or keys is going, so a second press steps on from there, not from part of the way. */
  const aim = useRef<Viewport | null>(null)
  const aimed = useCallback(() => aim.current ?? flow.getViewport(), [flow])
  // A hand's pan or zoom on the canvas moves the camera out from under an aim; a press on the zoom buttons doesn't.
  useEffect(() => {
    const element = stage.current?.querySelector<HTMLElement>(".canvas-root")
    if (!element) return
    const drop = () => { aim.current = null }
    element.addEventListener("wheel", drop, { passive: true, capture: true })
    element.addEventListener("pointerdown", drop, { passive: true, capture: true })
    return () => { element.removeEventListener("wheel", drop, { capture: true }); element.removeEventListener("pointerdown", drop, { capture: true }) }
  }, [])
  /** Zoom to `zoom` about the middle of what's visible, as a fit moves. Worked on where it stands, a box then stays where this puts it. */
  const zoomTo = useCallback(
    (zoom: number) => {
      if (store.focusedName.get()) {
        store.ports.focusZoomTo?.(zoom)
        return
      }
      const pane = stage.current?.querySelector(".canvas-root")?.getBoundingClientRect()
      if (!pane) return
      const from = aimed()
      const to = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, zoom))
      const left = document.querySelector(".tools")?.getBoundingClientRect().right ?? pane.left
      const right = document.querySelector(".drawer")?.getBoundingClientRect().left ?? pane.right
      const [x, y] = [(left + right) / 2 - pane.left, pane.height / 2]
      const view = { x: x - ((x - from.x) * to) / from.zoom, y: y - ((y - from.y) * to) / from.zoom, zoom: to }
      // The aim lasts until its glide lands, however late its frames come (cl-1027), not for a fixed time.
      aim.current = view
      if (store.inPlace) store.inPlace.moved = true
      const move = flow.setViewport(view, { duration: HERE_MS })
      glide(move)
      void move.then(() => { if (aim.current === view) aim.current = null })
    },
    [flow, store, aimed, glide],
  )
  const zoomBy = useCallback((by: 1 | -1) => {
    if (store.focusedName.get()) {
      store.ports.focusZoomBy?.(by)
      return
    }
    zoomTo(stepZoom(aimed().zoom, by))
  }, [store, aimed, zoomTo])
  /** Everything; a box worked on, it and what's under it as they were drawn in. */
  const fit = useCallback(() => {
    if (store.focusedName.get()) {
      store.ports.focusFit?.()
      return
    }
    aim.current = null
    glide(flow.fitView({ ...fitOver(), duration: HERE_MS }))
  }, [flow, store, glide])
  /** What's selected, else the box worked on. */
  const fitSelected = useCallback(() => {
    if (store.focusedName.get()) {
      store.ports.focusFit?.()
      return
    }
    const nodes = flow.getNodes().filter((node) => node.selected)
    if (!nodes.length) return fit()
    aim.current = null
    glide(flow.fitView({ ...fitOver(), maxZoom: 2.5, pruneOutliers: false, bounds: nodes.map((node) => node.bounds), duration: HERE_MS }))
  }, [flow, store, fit, glide])
  const zoomItems = useCallback(
    (): ZoomItem[] => [
      { label: "Zoom in", keys: keys("Mod", "+"), run: () => zoomBy(1) },
      { label: "Zoom out", keys: keys("Mod", "−"), run: () => zoomBy(-1) },
      { label: "Zoom to fit", keys: keys("Shift", "1"), run: fit },
      { label: "Zoom to selection", keys: keys("Shift", "2"), run: fitSelected, disabled: !store.inPlace && !flow.getNodes().some((node) => node.selected) },
      "rule",
      { label: "Zoom to 50%", run: () => zoomTo(0.5) },
      { label: "Zoom to 100%", keys: keys("Shift", "0"), run: () => zoomTo(1) },
      { label: "Zoom to 200%", run: () => zoomTo(2) },
    ],
    [flow, store, zoomBy, zoomTo, fit, fitSelected],
  )
  const choose = useCallback(() => picker.current?.click(), [])

  // The middle of what's visible: the canvas between whatever floats over it.
  const visibleCentre = useCallback(() => {
    const box = stage.current!.getBoundingClientRect()
    const left = document.querySelector(".tools")?.getBoundingClientRect().right ?? box.left
    const right = document.querySelector(".drawer")?.getBoundingClientRect().left ?? box.right
    return flow.screenToWorld({ x: (left + right) / 2, y: box.top + box.height / 2 })
  }, [flow])

  const picked = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => {
      const files = [...(event.target.files ?? [])]
      event.target.value = ""
      if (!files.length) return
      const columns = Math.ceil(Math.sqrt(files.length))
      const { x, y } = visibleCentre()
      placer.add(files, { x: x - (columns * CARD_WIDTH) / 2 + CARD_WIDTH / 2, y: y - (Math.ceil(files.length / columns) * CARD_WIDTH) / 2 + 16 })
    },
    [placer, visibleCentre],
  )

  // What's carried in the page, let go here: on a box that takes it, else by what it is.
  const land = useCallback(
    (load: Load, x: number, y: number) => {
      if (letGo(store, x, y)) return
      const point = flow.screenToWorld({ x, y })
      const under = boxAt(store, x, y)
      if (load.name) {
        const target = store.dropTargetAt(x, y, [])
        if (target) target.drop([load.name], x, y)
        else if (under) store.takeInto(under, [load.name])
        store.setHot(null)
        return
      }
      if (load.tool) placer.addTool(load.tool, point, load.fields)
      if (load.take && !(under && store.takePicture(under, load.take))) placer.addFile(load.take, point)
    },
    [placer, flow, store],
  )
  useEffect(() => {
    const el = stage.current
    if (!el) return
    const heard = (event: Event) => {
      const { load, x, y } = (event as LetGo).detail
      land(load, x, y)
    }
    el.addEventListener(LET_GO, heard)
    return () => el.removeEventListener(LET_GO, heard)
  }, [land])
  // While something's carried, what would take it says so.
  useEffect(
    () =>
      carriedAt.subscribe(() => {
        const at = carriedAt.get()
        if (at) carriedOver(store, at.x, at.y)
        else store.setHot(null)
      }),
    [store],
  )

  // Files from the computer: the browser's own drag.
  const drop = useCallback(
    (event: DragEvent) => {
      if (!hasFiles(event)) return
      event.preventDefault()
      setVeil(false)
      const point = flow.screenToWorld({ x: event.clientX, y: event.clientY })
      const under = boxAt(store, event.clientX, event.clientY)
      const files = [...event.dataTransfer.files]
      if (!files.length) return
      if (under && store.joins(under)) placer.join(files, under)
      else if (under && store.get(under)?.asset?.tool) placer.add(files, point, (other) => store.takeInto(under, [other]))
      else placer.add(files, point)
    },
    [placer, flow, store],
  )

  const moving = useCallback(() => {
    motion.current.hand = true
    showMotion()
  }, [showMotion])
  const moved = useCallback(
    (_: unknown, viewport: Viewport) => {
      // A programmed glide is counted separately from the hand's camera movement.
      motion.current.hand = false
      showMotion()
      if (store.focusedName.get() || visit.current) return
      if (store.projectId) keepViewport(store.projectId, viewport)
    },
    [store, keepViewport, showMotion],
  )

  const selectionChanged = useCallback(
    ({ nodes }: { nodes: readonly ElementNode[] }) => {
      store.select(nodes.map((node) => node.data.name))
      clearTimeout(settling.current)
      settling.current = setTimeout(() => {
        const selection = nodes.map((node) => node.data.name)
        if (store.projectId && saveSelection(store.projectId, selection)) keepView({ selection })
      }, 200)
    },
    [store, keepView],
  )

  /** The boxes selected. */
  const chosen = useCallback(() => flow.getNodes().filter((node) => node.selected && node.type === "element").map((node) => node.data.name), [flow])
  /** Only these selected: what was just copied, so Ctrl+D goes on from them as in Figma. */
  const selectOnly = useCallback(
    (names: string[]) => {
      if (!names.length) return
      const wanted = new Set(names)
      flow.replaceNodes(flow.getNodes().map((node) => (Boolean(node.selected) === wanted.has(node.data.name) ? node : { ...node, selected: wanted.has(node.data.name) })))
    },
    [flow],
  )
  useLayoutEffect(
    () =>
      store.bindPorts({
        fitHere: () => {},
        enterFocus,
        openHere,
        leaveHere,
        hereRenamed,
        duplicate: (names) => selectOnly(placer.duplicate(names)),
        placeFiles: (files, then, near) => {
          const by = near ? store.position(near) : null
          placer.add(files, by ? { x: by.x + (by.w ?? CARD_WIDTH) + CARD_WIDTH, y: by.y } : visibleCentre(), then)
        },
      }),
    [store, enterFocus, openHere, leaveHere, hereRenamed, selectOnly, placer, visibleCentre],
  )

  const draggedEls = (nodes: ElementNode[]) => {
    const ids = new Set(nodes.map(node => node.id))
    return [...document.querySelectorAll<HTMLElement>(".canvas-node[data-id]")].filter(element => ids.has(element.dataset.id!))
  }

  // While something's carried, what could take it says so, with no render of anything it isn't.
  const carrying = (held: boolean) => stage.current?.toggleAttribute("data-carrying", held)
  const dragStart = useCallback(
    (nodes: ElementNode[]) => {
      carrying(true)
      store.dragStarted(nodes)
    },
    [store],
  )
  const dragging = useCallback(
    (event: Pointing, nodes: ElementNode[]) => {
      const { clientX, clientY } = pointOf(event)
      // Alt or Option held, it's a copy that's carried: it goes where it's let go, into nothing.
      const copying = altHeld(event)
      stage.current?.toggleAttribute("data-copying", copying)
      if (copying) {
        stage.current?.removeAttribute("data-offering")
        store.updateDragSnap(nodes, true)
        return store.setHot(null)
      }
      const names = nodes.map((node) => node.data.name)
      const { target, why } = store.offered(clientX, clientY, names, draggedEls(nodes))
      if (!why) target?.over(names, clientX, clientY)
      const offering = Boolean(target) && !why
      stage.current?.toggleAttribute("data-offering", offering)
      store.updateDragSnap(nodes, offering)
    },
    [store],
  )
  const clearDrag = useCallback(() => {
    carrying(false)
    stage.current?.removeAttribute("data-offering")
    stage.current?.removeAttribute("data-copying")
    store.refusing.set(null)
    store.snapPreview.set(null)
    store.setHot(null)
  }, [store])
  const dragCancel = useCallback((nodes: ElementNode[]) => {
    store.dragDropped(nodes)
    clearDrag()
  }, [store, clearDrag])
  const dragStop = useCallback(
    (event: Pointing, nodes: ElementNode[]) => {
      if (!nodes.some((node) => store.isDragging(node.data.name))) return
      // Let go with Alt or Option held, copies land there and what was carried goes back where it was, as in Figma.
      if (altHeld(event)) {
        const copies = nodes.flatMap((node) => (node.type === "element" ? (copyOf(store, node.data.name, true) ?? []) : []))
        dragCancel(nodes)
        if (copies.length) selectOnly(placer.paste(copies, middleOf(copies), "Copied"))
        return
      }
      const { clientX, clientY } = pointOf(event)
      const { target, why } = store.offered(clientX, clientY, nodes.map((node) => node.data.name), draggedEls(nodes))
      clearDrag()
      if (!target) {
        return store.dragStopped(nodes)
      }
      // Let go on what takes boxes, what was carried goes back where it was: a drop is never a move, a refused one included.
      store.dragDropped(nodes)
      if (why) say(why)
      else target.drop(nodes.map((node) => node.data.name), clientX, clientY)
    },
    [store, placer, selectOnly, clearDrag, dragCancel],
  )

  /** On a box's picture, the arrows walk its row one take at a time, and Enter approves the one showing, or unapproves it. */
  const stepTakes = useCallback(
    (name: string, event: KeyboardEvent) => {
      const view = store.get(name)
      const asset = view?.asset
      if (!view || !asset || view.ui.hereWords || event.target instanceof HTMLSelectElement || !["ArrowLeft", "ArrowRight", "Enter"].includes(event.key)) return false
      // Enter on a focused control presses it (Rename, Render, a menu's item): it never steps or edits a take (cl-1053).
      if (event.key === "Enter" && event.target instanceof Element && event.target.closest("button, a[href], [role=button], [role=menuitem], [role=option], [role=tab]")) return false
      const row = asset.kind === "image" ? [...(asset.prefixes ?? [])] : [...(asset.prefixes ?? [])].reverse()
      const currentNumber = shownOf(view)?.number ?? viewedFailedVersion(view)?.number
      const at = row.findIndex((version) => version.number === currentNumber)
      if (at < 0) return false
      event.preventDefault()
      if (event.key === "Enter") {
        if (row[at].failure) return true
        if (asset.kind === "image") store.beginImageEdit(name)
        else store.toggleApproved(name, row[at].number)
        return true
      }
      const next = row[at + (event.key === "ArrowLeft" ? -1 : 1)]
      if (next) {
        store.pickTake(name, next.number)
        requestAnimationFrame(() => document.querySelector(".card.here .take.on")?.scrollIntoView({ block: "nearest", inline: "nearest" }))
      }
      return true
    },
    [store],
  )

  useEffect(() => {
    if (!active || comparing) return
    const key = (event: KeyboardEvent) => {
      if (event.defaultPrevented) return
      // Bubbling up to here: a name field or the names offered in a text has taken its own Esc, and a menu goes first.
      const here = store.inPlace?.name
      if (event.key === "Escape" && here && !store.menu.get() && store.get(here)?.ui.draftName === undefined) return leaveHere()
      // Never leak keystrokes into canvas hotkeys while gliding into Focus (its input is still hidden) or gliding back from it.
      if (store.focusEntering.get() || motion.current.homing) return
      // Undo and redo are the project's, but in a field with words in it, which keeps its own.
      const letter = event.key.toLowerCase()
      if ((event.metaKey || event.ctrlKey) && !event.altKey && (letter === "z" || letter === "y") && !words(event.target)) {
        event.preventDefault()
        if (letter === "y" || event.shiftKey) store.redo()
        else store.undo()
        return
      }
      if (typing(event.target)) return
      if (here && isFocusedRenameShortcut(event)) {
        event.preventDefault()
        store.openName(here)
        return
      }
      if (here && stepTakes(here, event)) return
      const command = event.metaKey || event.ctrlKey
      if (event.key === "Escape") {
        store.menu.set(null)
        for (const node of flow.getNodes()) {
          const placing = placingOf(store.get(node.data.name))
          if (node.selected && placing && placing.stage !== "adding") store.cancel(node.data.name)
        }
        flow.replaceNodes(flow.getNodes().map((node) => (node.selected ? { ...node, selected: false } : node)))
      } else if (event.key === "Delete" || (event.key === "Backspace" && (here ? command : !command))) {
        // What's selected goes, with Undo; inside Focus require Delete or Cmd/Ctrl+Backspace so an accidental Backspace never deletes the box. A take goes by its own ✕ or menu.
        const names = here ? [here] : flow.getNodes().filter((node) => node.selected && node.type === "element").map((node) => node.data.name)
        if (!names.length) return
        event.preventDefault()
        if (here) leaveHere()
        store.remove(names)
      } else if (command && !event.altKey && !event.shiftKey && letter === "d") {
        // Duplicate, as in Figma, and never the browser's bookmark: what's selected, else the box worked on.
        event.preventDefault()
        store.ports.duplicate(here ? [here] : chosen())
      } else if (command && event.key.toLowerCase() === "a") {
        event.preventDefault()
        flow.replaceNodes(flow.getNodes().map((node) => ({ ...node, selected: true })))
      } else if ((command && event.key === "0") || (!command && event.shiftKey && event.code === "Digit0")) {
        event.preventDefault()
        zoomTo(1)
      } else if (event.key === "=" || event.key === "+") {
        event.preventDefault()
        zoomBy(1)
      } else if (event.key === "-" || event.key === "_") {
        event.preventDefault()
        zoomBy(-1)
      } else if (!command && ((event.key === "f" && !event.altKey && !event.shiftKey && !store.focusedName.get()) || (event.shiftKey && event.code === "Digit1"))) {
        fit()
      } else if (!command && event.shiftKey && event.code === "Digit2") {
        fitSelected()
      }
    }
    window.addEventListener("keydown", key)
    return () => window.removeEventListener("keydown", key)
  }, [active, comparing, flow, store, fit, fitSelected, zoomTo, zoomBy, leaveHere, stepTakes, chosen])

  // A text copies and pastes its own, and so does any selection of words on the page.
  useEffect(() => {
    // A paste into review must never add a version to the underlying focused image.
    if (!active || comparing) return
    const copy = (event: ClipboardEvent) => {
      if (typing(event.target) || !event.clipboardData || !document.getSelection()?.isCollapsed) return
      const here = store.inPlace?.name
      if (copyBoxes(store, client, here ? [here] : chosen(), event.clipboardData)) event.preventDefault()
    }
    const paste = (event: ClipboardEvent) => {
      const data = event.clipboardData
      if (typing(event.target) || !data) return
      const own = ownCopy(store, data)
      const files = [...data.files].filter((file) => file.type.startsWith("image/"))
      if (!own && !files.length) return
      event.preventDefault()
      const here = store.inPlace?.name
      // On a picture with no tool, a picture is its next version.
      const joins = here && store.joins(here) && !store.get(here)?.ui.hereWords ? here : null
      // At the pointer when it's on the canvas, else beside what was copied, as in Figma.
      const point = pointer.current ? flow.screenToWorld(pointer.current) : null
      const one = own?.length === 1 ? own[0] : null
      if (joins && one && "file" in one && one.file.from !== joins) store.takePicture(joins, one.file)
      else if (own) selectOnly(placer.paste(own, point))
      else if (joins) placer.join(files, joins)
      else placer.pasteFiles(files, point ?? visibleCentre())
    }
    window.addEventListener("copy", copy)
    window.addEventListener("paste", paste)
    return () => {
      window.removeEventListener("copy", copy)
      window.removeEventListener("paste", paste)
    }
  }, [active, comparing, store, client, flow, placer, visibleCentre, chosen, selectOnly])

  // Every box's node is handed these: made once, so drawing the canvas again draws no box again.
  // A click selects a box, and only it (Shift, Ctrl or Cmd add to what's selected); a double click or tap opens it (Paul, 11-12).
  const nodeClicked = useCallback(
    (event: MouseEvent, node: ElementNode) => {
      if (event.shiftKey || event.metaKey || event.ctrlKey) return
      flow.replaceNodes(flow.getNodes().map((held) => (Boolean(held.selected) === (held.id === node.id) ? held : { ...held, selected: held.id === node.id })))
    },
    [flow],
  )
  const focusNode = useCallback(
    (name: string, options?: { immediate?: boolean }) => {
      const view = store.get(name)
      if (!store.projectId || !view?.asset || placingOf(view) || view.ui.draftName !== undefined) return
      if (store.focusedName.get() === name) return
      flow.replaceNodes(flow.getNodes().map((held) => (held.selected ? { ...held, selected: false } : held)))
      writeHere(name, options)
      navigate(to(focusedAssetPath(name)))
    },
    [store, flow, writeHere, navigate, to],
  )
  const nodeDoubleClicked = useCallback((event: MouseEvent, node: ElementNode) => {
    if (node.type !== "element" || event.shiftKey || event.metaKey || event.ctrlKey || isControl(event.target)) return
    focusNode(node.data.name)
  }, [focusNode])
  // A click on open canvas leaves the box worked on, unless its press began on a box: a selection or a drag let go out here.

  const paneClicked = useCallback(() => {
    if (!store.focusedName.get() && pressBeganOutside((element) => Boolean(element.closest(".canvas-node, .canvas-selection")))) leaveHere()
  }, [store, leaveHere])
  // A double click on open canvas starts words there (Paul, 11-16: "there is no way to just start typing text"): a Text box, as Tools › Text
  // drops one, opened immediately on its words so typing never drops during an entry glide.
  const paneDoubleClicked = useCallback((_: MouseEvent, at: { x: number; y: number }) => {
    if (!store.projectId || store.focusedName.get()) return
    focusNode(placer.addTool(TEXT_TOOL, at), { immediate: true })
  }, [store, placer, focusNode])
  const nodeMenu = useCallback(
    (event: MouseEvent, node: ElementNode) => {
      if (node.type !== "element") return
      event.preventDefault()
      store.menu.set({ name: node.data.name, x: event.clientX, y: event.clientY })
    },
    [store],
  )
  const nodeDragStart = useCallback((_: unknown, __: unknown, nodes: ElementNode[]) => dragStart(nodes), [dragStart])
  const nodeDrag = useCallback((event: Pointing, _: unknown, nodes: ElementNode[]) => dragging(event, nodes), [dragging])
  const nodeDragStop = useCallback((event: Pointing, _: unknown, nodes: ElementNode[]) => dragStop(event, nodes), [dragStop])

  const band = useCameraValue((view) => bandOf(view.zoom))
  // A selected box's ring keeps its width on screen: the zoom in steps of two, so a zoom sets it only as it crosses one.
  const unzoom = useCameraValue((view) => 2 ** -Math.ceil(Math.log2(view.zoom || 1)))
  useLayoutEffect(() => stage.current?.style.setProperty("--unzoom", String(unzoom)), [unzoom])
  // A box's name keeps the body size on screen as the canvas zooms out (cl-958), as far as the room above a box allows (shown.ts nameZoomOf):
  // the zoom's inverse in quarter steps, so it's set only as a zoom crosses one. On the boxes' layer, not the stage: a custom property changed
  // over the sheet restyles it whole, and it's painted again (cl-895).

  // The list a box's controls come from, whatever the panel is searching.
  useEffect(() => {
    if (listed) store.addTools(listed.tools)
  }, [store, listed])

  return (
    <CanvasStoreProvider value={store}>
      <ToolPanel
        project={readable}
        shut={shut}
        setShut={(next) => {
          if (store.focusedName.get()) return
          setShut(next)
          saveToolsShut(next)
        }}
        onPlace={(tool) => {
          if (store.focusedName.get()) return
          placer.addTool(tool, visibleCentre())
        }}
      />
      <div
        ref={stage}
        className="stage"
        data-tools={shut ? "shut" : "open"}
        data-lod={band}
        onPointerMove={(event) => {
          pointer.current = { x: event.clientX, y: event.clientY }
        }}
        onPointerLeave={() => {
          pointer.current = null
        }}
        onDragEnter={(event) => {
          if (hasFiles(event)) setVeil(true)
        }}
        onDragOver={(event) => {
          if (!hasFiles(event)) return
          event.preventDefault()
          event.dataTransfer.dropEffect = "copy"
        }}
        onDragLeave={(event) => {
          if (!event.currentTarget.contains(event.relatedTarget as globalThis.Node | null)) setVeil(false)
        }}
        onDrop={drop}
      >
        <Sheet />
        <Dots />
        <Suspense fallback={null}>
          <Stage
            store={store}
            onReady={() => store.ports.onPlaced?.()}
            active={active}
            disabled={comparing || Boolean(focusedName) || homing}
            locked={homing}
            onMoveStart={moving}
            onSelectionChange={selectionChanged}
            onMoveEnd={moved}
            onNodeClick={nodeClicked}
            onNodeDoubleClick={nodeDoubleClicked}
            onPaneClick={paneClicked}
            onPaneDoubleClick={paneDoubleClicked}
            onNodeContextMenu={nodeMenu}
            onDragStart={nodeDragStart}
            onDrag={nodeDrag}
            onDragStop={nodeDragStop}
            onDragCancel={dragCancel}
          >
            {unread ? <Unread {...unread} /> : active && <Empty choose={choose} />}
          </Stage>
        </Suspense>
        <Zoom zoomBy={zoomBy} items={zoomItems} />
        {active && !focusedName && !comparing && !unread && <BackToContent onFit={fit} />}
        {veil && <div className="dropveil" />}
      </div>
      {active && focusedName && (
        <Suspense fallback={null}>
          <FocusedViewport name={focusedName} onClose={leaveHere} onCopyVersion={(file, x, y) => {
            leaveHere()
            requestAnimationFrame(() => placer.addFile({ ...file, copy: true }, flow.screenToWorld({ x, y })))
          }} />
        </Suspense>
      )}
      {opened && <Addressed name={opened} enter={enterAddressed} leave={leaveHere} pendingRenameTo={pendingRenameTo} />}
      {active && <AssetMenu />}
      {comparing && readable && read?.assets && (
        <Suspense fallback={null}>
          <CompareTakes project={readable} assets={read.assets} />
        </Suspense>
      )}
      <input ref={picker} className="picker" type="file" multiple accept={ACCEPT} onChange={picked} aria-label="Add a file" />
      {history && createPortal(<HistoryControls onAddFiles={choose} />, history)}
      {projectId && <ProjectSync id={projectId} />}
    </CanvasStoreProvider>
  )
})

/** Always mounted: everything else is a drawer over it, so opening one loses no viewport, no draft and no import in flight. */
export const CanvasHost = memo(function CanvasHost(props: CanvasProps) {
  const { client, stream } = useConnection()
  // A first drop adopts a newly created project without unmounting its in-flight placer.
  const [openedProject] = useState(props.projectId)
  const view = useQuery({ ...projectViewQuery(client, stream, props.projectId ?? ""), enabled: Boolean(openedProject && props.projectId) })
  // A project Calcifer refuses to read (a newer schema, say) still opens its canvas: it says why there, and the tools stay.
  if (openedProject && !view.data && !(view.error instanceof ApiError)) {
    return <div className="empty-canvas"><p>{view.error ? "Couldn't load this project's canvas." : "Opening project…"}</p>{view.error && <button className="tb" onClick={() => void view.refetch()}>Retry</button>}</div>
  }
  return <ReadyCanvas {...props} />
})

function ReadyCanvas(props: CanvasProps) {
  const [board] = useState(() => new Board(loadViewport(props.projectId)))
  return <BoardProvider board={board}><Canvas {...props} /></BoardProvider>
}

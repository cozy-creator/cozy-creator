import { CancelledError, hashKey, type Query, useQuery, useQueryClient } from "@tanstack/react-query"
import { Board } from "./board/Board"
import { BoardProvider, useBoard, useCameraValue, useNodesValue } from "./board/context"
import { lazy, memo, Suspense, useCallback, useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore } from "react"
import { createPortal } from "react-dom"
import { useMatch, useNavigate, useSearchParams } from "react-router-dom"
import { ApiError } from "../api/client"
import { lost } from "../api/outbox"
import { isProjectRetired } from "../api/transport"
import { canvasQuery, machinesQuery, projectQuery, projectsQuery, projectViewQuery, toolsQuery } from "../api/queries"
import { Unopened, useGone, useTo } from "../app/project"
import { visits } from "../app/trail"
import { useConnection } from "../app/Connection"
import { useRewriterSetting } from "../panels/common"
import { loadSelection, loadToolsShut, loadViewed, loadViewport, saveToolsShut } from "../app/view"
import type { Canvas } from "../api/calcifer"
import type { Project } from "../types"
import { type Ask, asked, askNew, type Come, giveUp } from "../app/making"
import { here } from "../ui/inPlace"
import { useSignal } from "../ui/signal"
import { isAssistant } from "./assistant"
import { AssistantButton, AssistantCard } from "./AssistantCard"
import { AssetMenu } from "./AssetMenu"
import { TakeActionPanel } from "./TakeActionPanel"
import { CARD_WIDTH, CanvasStore, type ElementNode } from "./CanvasStore"
import { CanvasStoreProvider, useCanvasStore, useElement } from "./context"
import { TEXT_TOOL } from "./controls"
import { focusedAssetPath } from "./focusedRename"
import { HistoryControls } from "./HistoryControls"
import { useBoardAside } from "./hooks/useBoardAside"
import { useCanvasShortcuts } from "./hooks/useCanvasShortcuts"
import { fitOver, useFocusCameraController } from "./hooks/useFocusCameraController"
import { useFocusPrefetcher } from "./hooks/useFocusPrefetcher"
import { ACCEPT, useProjectDropHandler } from "./hooks/useProjectDropHandler"
import { useViewportPersistence } from "./hooks/useViewportPersistence"
import { Placer } from "./place"
import { seen } from "./room"
import { Dots, Sheet } from "./Sheet"
import { bandOf, madeHere } from "./shown"
import { isControl, pressBeganOutside } from "../ui/press"
import { ToolPanel } from "./ToolPanel"
import { ZoomControl, type ZoomItem } from "./ZoomControl"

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
    if (canvasError && !lost(canvasError) && !isProjectRetired(canvasError)) here("Couldn't load where the boxes are", canvasError)
  }, [canvasError])
  useEffect(() => {
    const controller = new AbortController()
    const readHistory = () => void stream.whenShown(id, controller.signal).then(() => store.history.read(), () => {})
    readHistory()
    const unsubscribe = stream.subscribe((event) => {
      if (event.type === "canvas" && event.id === id) store.applyRows(event.cards, event.seq)
      if (event.type === "history" && event.id === id) store.history.onEvent(event.undo, event.redo)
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
  const rewriter = useRewriterSetting()
  useEffect(() => store.setRewriter(rewriter), [store, rewriter])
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
  missing,
  pendingRenameTo,
}: {
  name: string
  enter: (name: string) => void
  leave: () => void
  missing: () => void
  pendingRenameTo: { current: string | null }
}) {
  const store = useCanvasStore()
  const navigate = useNavigate()
  const to = useTo()
  const view = useElement(name)
  const there = Boolean(view)
  const its = isAssistant(view?.asset)
  const names = useSignal(store.names)
  const open = useRef<string | undefined>(undefined)
  const visit = useSignal(visits)
  // biome-ignore lint/correctness/useExhaustiveDependencies: names tells it the project has been read, and visit that it was left and gone back to
  useEffect(() => {
    if (its) {
      // The assistant is no box: its chat opens instead.
      store.openAssistant(true)
      navigate(to(), { replace: true })
    } else if (there) {
      if (pendingRenameTo.current === name) pendingRenameTo.current = null
      open.current = name
      enter(name)
    } else if (store.hasRead) {
      // Wait only while an active in-Focus rename just navigated to `pendingRenameTo.current`.
      const pendingTo = pendingRenameTo.current
      if (pendingTo && store.focusedName.get() === pendingTo && Boolean(store.get(pendingTo))) return
      // Gone while it was open, or before it was gone to.
      if (open.current === name) leave()
      else missing()
    }
  }, [there, its, name, visit, names, store, enter, leave, missing, pendingRenameTo, navigate, to])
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

/** One line, and it does what it says when clicked too. With no project open, what to do instead (cl-980). */
function Empty({ choose }: { choose: () => void }) {
  const store = useCanvasStore()
  useSignal(store.names)
  const empty = useNodesValue((nodes) => nodes.length === 0)
  const making = useSignal(asked)
  const { client } = useConnection()
  const { data, isPending } = useQuery(projectsQuery(client))
  if (!empty || (store.projectId && !store.hasRead) || !store.empty) return null
  if (!store.projectId) return making || isPending ? null : (
    <div className="empty-canvas">
      {/* Kept from the window, where a click beside a new project puts it away. */}
      <button type="button" className="home-line" onClick={(event) => { event.stopPropagation(); askNew() }}>
        {data?.projects.length === 0 ? "Start your first project" : "Start a new project"}
      </button>
    </div>
  )
  return (
    <div className="empty-canvas">
      <button type="button" onClick={choose}>
        Drop pictures, videos or sounds here
      </button>
    </div>
  )
}

type CanvasProps = {
  projectId: string | null
  active: boolean
  history: HTMLElement | null
  /** Where in the header the assistant's button stands. */
  assistant: HTMLElement | null
  onAdopt: (id: string, code: string) => void
}

const Canvas = memo(function Canvas({ projectId, active, history, assistant, onAdopt }: CanvasProps) {
  const { client, queries, stream, outbox, canvases, keepCanvas } = useConnection()
  const flow = useBoard()
  const navigate = useNavigate()
  const to = useTo()
  // One per project for as long as the tab is open (bounded by LRU in Connection): a tab gone to and back finds what it showed, and what's still waiting for Calcifer shows as done.
  // One a code reload left is another class's, and is made again.
  const [store] = useState(() => {
    const kept = projectId ? canvases.get(projectId) : undefined
    if (kept instanceof CanvasStore && kept.active) return kept
    const made: CanvasStore = new CanvasStore(client, outbox.scoped(() => made.projectId, projectId), projectId, loadSelection(projectId), loadViewed(projectId))
    return made
  })
  const focusedName = useSignal(store.focusedName)
  useFocusPrefetcher({ client, store, projectId, active, focusedName })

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
    create: () => new Promise<Come>((resolve, reject) => {
      giveUp()
      const ask: Ask = { by: "drop", resolve, reject }
      creating.current = ask
      asked.set(ask)
    }),
  }))
  useEffect(() => () => { if (creating.current && asked.get() === creating.current) giveUp() }, [])

  const [shut, setShut] = useState(loadToolsShut)
  const opened = useMatch("/p/:code/nodes/:name")?.params.name
  const stage = useRef<HTMLDivElement>(null)
  const pointer = useRef<{ x: number; y: number } | null>(null)
  const copyVersionRaf = useRef(0)
  useEffect(() => () => { cancelAnimationFrame(copyVersionRaf.current); copyVersionRaf.current = 0 }, [])
  useLayoutEffect(() => {
    if (active) return
    // Keep draft/import owners alive under the cover, while closing any mention
    // popup portaled outside its hidden DOM subtree. Shell pauses covered media.
    if (document.activeElement instanceof HTMLElement && stage.current?.contains(document.activeElement)) document.activeElement.blur()
  }, [active, store, flow])

  const camera = useFocusCameraController({ store, flow, stage, projectId, opened, focusedName, shut, setShut, navigate, to })
  const persistence = useViewportPersistence({
    client, outbox, store, flow, projectId, opened, navigate, to,
    onCameraMoveEnd: camera.onCameraMoveEnd,
    isInVisit: camera.isInVisit,
    onFirstDraw: prefetchOverlays,
  })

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
  useBoardAside(store, flow, camera.homing, persistence.settled && Boolean(readable))
  const comparing = Boolean(active && readable && read && wantsCompare)
  const { data: listed } = useQuery(toolsQuery(client, "", readable))

  // The middle of what's visible: the canvas between whatever floats over it.
  const visibleCentre = useCallback(() => {
    const box = stage.current!.getBoundingClientRect()
    const { left, right } = seen()
    return flow.screenToWorld({ x: (left + right) / 2, y: box.top + box.height / 2 })
  }, [flow])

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
        enterFocus: camera.enterFocus,
        openHere: camera.openHere,
        leaveHere: camera.leaveHere,
        hereRenamed: camera.hereRenamed,
        duplicate: (names) => selectOnly(placer.duplicate(names)),
        modelDetail: (name) => queries.fetchQuery({ queryKey: ["model", name], queryFn: () => client.model(name), staleTime: 60_000, retry: false })
          // A card closed meanwhile takes back what it had asked itself: this one still wants it.
          .catch((error) => error instanceof CancelledError ? client.model(name) : Promise.reject(error)),
        placeFiles: (files, dropper, near) => {
          const by = near ? store.position(near) : null
          placer.add(files, by ? { x: by.x + (by.w ?? CARD_WIDTH) + CARD_WIDTH, y: by.y } : visibleCentre(), dropper)
        },
      }),
    [store, client, queries, camera.enterFocus, camera.openHere, camera.leaveHere, camera.hereRenamed, selectOnly, placer, visibleCentre],
  )

  const drops = useProjectDropHandler({ active, store, flow, placer, stage, visibleCentre, selectOnly })
  const { onDragEnter, onDragOver, onDragLeave, onDrop } = drops
  const dropping = { onDragEnter, onDragOver, onDragLeave, onDrop }
  useCanvasShortcuts({
    active, comparing, store, client, flow, placer, pointer, visibleCentre, chosen, selectOnly,
    isHoming: camera.isHoming,
    leaveHere: camera.leaveHere,
    zoomTo: camera.zoomTo,
    zoomBy: camera.zoomBy,
    fit: camera.fit,
    fitSelected: camera.fitSelected,
  })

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
      if (!store.projectId || !view?.asset || view.ui.draftName !== undefined) return
      if (store.focusedName.get() === name) return
      flow.replaceNodes(flow.getNodes().map((held) => (held.selected ? { ...held, selected: false } : held)))
      camera.writeHere(name, options)
      navigate(to(focusedAssetPath(name)))
    },
    [store, flow, camera.writeHere, navigate, to],
  )
  const nodeDoubleClicked = useCallback((event: MouseEvent, node: ElementNode) => {
    if (node.type !== "element" || event.shiftKey || event.metaKey || event.ctrlKey || isControl(event.target)) return
    focusNode(node.data.name)
  }, [focusNode])
  // A click on open canvas leaves the box worked on, unless its press began on a box: a selection or a drag let go out here.
  const paneClicked = useCallback(() => {
    if (!store.focusedName.get() && pressBeganOutside((element) => Boolean(element.closest(".canvas-node, .canvas-selection")))) camera.leaveHere()
  }, [store, camera.leaveHere])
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

  const band = useCameraValue((view) => bandOf(view.zoom))
  // A selected box's ring keeps its width on screen: the zoom in steps of two, so a zoom sets it only as it crosses one.
  const unzoom = useCameraValue((view) => 2 ** -Math.ceil(Math.log2(view.zoom || 1)))
  useLayoutEffect(() => stage.current?.style.setProperty("--unzoom", String(unzoom)), [unzoom])

  // The list a box's controls come from, whatever the panel is searching.
  useEffect(() => {
    if (listed) store.addTools(listed.tools)
  }, [store, listed])

  return (
    <CanvasStoreProvider value={store}>
      {readable && <AssistantButton slot={assistant} />}
      {/* In Focus too, till its left column holds the talk (cl-1927). */}
      {readable && <AssistantCard project={readable} />}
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
        {...dropping}
      >
        <Sheet />
        <Dots />
        <Suspense fallback={null}>
          <Stage
            store={store}
            onReady={() => store.ports.onPlaced?.()}
            active={active}
            disabled={comparing || Boolean(focusedName) || camera.homing}
            locked={camera.homing}
            onMoveStart={camera.onCameraMoveStart}
            onSelectionChange={persistence.selectionChanged}
            onMoveEnd={persistence.onMoveEnd}
            onNodeClick={nodeClicked}
            onNodeDoubleClick={nodeDoubleClicked}
            onPaneClick={paneClicked}
            onPaneDoubleClick={paneDoubleClicked}
            onNodeContextMenu={nodeMenu}
            onDragStart={drops.nodeDragStart}
            onDragStop={drops.nodeDragStop}
            onDragCancel={drops.dragCancel}
          >
            {unread ? <Unread {...unread} /> : active && <Empty choose={drops.choose} />}
          </Stage>
        </Suspense>
        <Zoom zoomBy={camera.zoomBy} items={camera.zoomItems} />
        {active && !focusedName && !comparing && !unread && <BackToContent onFit={camera.fit} />}
        {drops.veil && <div className="dropveil" />}
      </div>
      {active && focusedName && (
        <Suspense fallback={null}>
          <FocusedViewport name={focusedName} dropping={dropping} veil={drops.veil} ways={camera} onClose={camera.leaveHere} onCopyVersion={(file, x, y) => {
            camera.leaveHere()
            cancelAnimationFrame(copyVersionRaf.current)
            copyVersionRaf.current = requestAnimationFrame(() => {
              copyVersionRaf.current = 0
              placer.addFile({ ...file, copy: true }, flow.screenToWorld({ x, y }))
            })
          }} />
        </Suspense>
      )}
      {opened && <Addressed name={opened} enter={camera.enterAddressed} leave={camera.leaveHere} missing={camera.missing} pendingRenameTo={camera.pendingRenameTo} />}
      {active && <AssetMenu />}
      {active && <TakeActionPanel />}
      {comparing && readable && read?.assets && (
        <Suspense fallback={null}>
          <CompareTakes project={readable} assets={read.assets} />
        </Suspense>
      )}
      <input ref={drops.picker} className="picker" type="file" multiple accept={ACCEPT} onChange={drops.picked} aria-label="Add a file" />
      {history && createPortal(<HistoryControls onAddFiles={drops.choose} />, history)}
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

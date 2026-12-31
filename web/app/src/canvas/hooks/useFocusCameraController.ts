// Thin React camera & Focus lifecycle controller over `focusCameraFsm` (#4650 §3.1).
import { hasTimeline, opensOnChat } from "../timeline/opens"
import { type RefObject, useCallback, useEffect, useRef, useState } from "react"
import type { NavigateFunction } from "react-router-dom"
import { boxHere, cameBack, showsBox, trail, viewBefore, visits } from "../../app/trail"
import { saveViewport } from "../../app/view"
import type { Board } from "../board/Board"
import type { Viewport } from "../board/Camera"
import type { CanvasStore } from "../CanvasStore"
import { room, seen } from "../room"
import { focusedAssetPath } from "../focusedRename"
import type { Box } from "../graph"
import { aspectOf, bodyBox, HEAD, onlyFailed, shownOf, takingOf, viewedTake } from "../shown"
import { keys, stepZoom, ZOOMS, type ZoomItem } from "../ZoomControl"
import {
  computeFocusViewport,
  FOCUS_DURATION_MS,
  type FocusCameraCommand,
  type FocusCameraEvent,
  type FocusCameraState,
  type FocusRoom,
  INITIAL_FOCUS_CAMERA_STATE,
  isFocusedOrEntering,
  isHomingState,
  sameViewport,
  stepFocusCamera,
} from "./focusCameraFsm"

const [MIN_ZOOM, MAX_ZOOM] = [ZOOMS[0], ZOOMS[ZOOMS.length - 1]]
/** How long a canvas camera action, including entering or leaving Focus, takes. */
export const HERE_MS = FOCUS_DURATION_MS
/** Entering or leaving Focus: the camera's move and the other boxes' fade with it (cl-1198), at once for a reader who asks for less motion. */
export const focusMs = () => (matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : HERE_MS)

/** What a fit leaves free at each side: what floats there, and some air. */
export const clearOf = () => {
  const { left, right, top } = room()
  return {
    left: left + 24,
    top: top + 12,
    right: innerWidth - right + 24,
    bottom: Math.max(24, innerHeight - (document.querySelector(".zoom")?.getBoundingClientRect().top ?? innerHeight) + 12),
  }
}

/** A fit, clear of what floats over the canvas. */
export const fitOver = () => {
  const { left, top, right, bottom } = clearOf()
  return { maxZoom: 1, padding: { top, right, bottom, left } }
}

interface PendingTravel {
  readonly owner: NonNullable<CanvasStore["inPlace"]>
  readonly body: Box
  readonly token: number
  started: boolean
  targetViewport: Viewport | null
}

export interface UseFocusCameraControllerOptions {
  store: CanvasStore
  flow: Board
  stage: RefObject<HTMLDivElement | null>
  projectId: string | null
  opened: string | undefined
  focusedName: string | null
  shut: boolean
  setShut: (shut: boolean) => void
  navigate: NavigateFunction
  to: (tail?: string) => string
}

export interface FocusCameraController {
  homing: boolean
  isHoming: () => boolean
  isInVisit: () => boolean
  pendingRenameTo: { current: string | null }
  onCameraMoveStart: () => void
  onCameraMoveEnd: () => void
  writeHere: (name: string, options?: { immediate?: boolean }) => void
  openHere: (name: string) => void
  stopWriting: () => void
  leaveHere: () => void
  before: () => { by: number; name?: string } | null
  goBack: () => void
  missing: () => void
  hereRenamed: (name: string) => void
  enterFocus: (room: FocusRoom | null) => void
  enterAddressed: (name: string) => void
  zoomTo: (zoom: number) => void
  zoomBy: (by: 1 | -1) => void
  fit: () => void
  fitSelected: () => void
  zoomItems: () => ZoomItem[]
}

export function useFocusCameraController({
  store,
  flow,
  stage,
  projectId,
  opened,
  focusedName,
  shut,
  setShut,
  navigate,
  to,
}: UseFocusCameraControllerOptions): FocusCameraController {
  const fsmRef = useRef<FocusCameraState>(INITIAL_FOCUS_CAMERA_STATE)
  const tokenRef = useRef(0)
  const travelRef = useRef<PendingTravel | null>(null)
  const fallbackRef = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  const unmountedRef = useRef(false)
  /** The visit that Focus has just left, while the address still says so. */
  const closing = useRef<number | null>(null)
  /** The visit that Back has been asked to leave. */
  const left = useRef<number | null>(null)
  const pendingRenameTo = useRef<string | null>(null)
  const openedNow = useRef(opened)
  openedNow.current = opened
  const shutNow = useRef(shut)
  shutNow.current = shut
  /** Where the last zoom of the buttons or keys is going, so a second press steps on from there, not from part of the way. */
  const aim = useRef<Viewport | null>(null)

  /** On its way back from Focus: the canvas takes no hand until it's there, so a wheel still gliding can't stop it at the box's zoom. */
  const [homing, setHomingState] = useState(false)
  /** The stage says `data-moving` while its camera moves: a glide asked for, a hand's pan or zoom, the way back from Focus. On the element, not in
   *  state, so a pan renders nothing. What a test waits out. */
  const motion = useRef({ glides: 0, hand: false })
  const showMotion = useCallback(() => {
    const { glides, hand } = motion.current
    stage.current?.toggleAttribute("data-moving", glides > 0 || hand || isHomingState(fsmRef.current))
  }, [stage])

  /** A camera move asked for: moving from now until it ends, landed or stopped on the way (the Camera says either). */
  const glide = useCallback(
    (move: Promise<boolean>, then?: () => void) => {
      motion.current.glides += 1
      showMotion()
      let done = false
      const ended = () => {
        if (done) return
        done = true
        motion.current.glides = Math.max(0, motion.current.glides - 1)
        showMotion()
        if (!unmountedRef.current) then?.()
      }
      void move.then(ended, ended)
    },
    [showMotion],
  )

  const clearFallback = useCallback(() => {
    clearTimeout(fallbackRef.current)
    fallbackRef.current = undefined
  }, [])

  /** The take a person looked at stays the one that shows, as Focus opens and closes, unless a newer one was made meanwhile. */
  const stays = useCallback((name: string) => {
    const rec = store.get(name)
    store.view(name, rec && !rec.ui.newer ? viewedTake(rec)?.number : undefined)
  }, [store])

  /** Focus is off box `name`: on the canvas again, or on another box. */
  const closed = useCallback((name: string) => {
    store.leaves(name)
    store.snapshotActiveDraft(name)
    void store.save(name)
    store.patchUi(name, {
      here: undefined,
      hereWords: undefined,
      focusTab: undefined,
      newTimeline: undefined,
      tabBadge: undefined,
      focusedShotId: undefined,
      characterLook: undefined,
      characterDraft: undefined,
      characterPreview: undefined,
      characterSheet: undefined,
    })
    stays(name)
  }, [store, stays])

  const releaseStoreFocus = useCallback(() => {
    travelRef.current = null
    const held = store.inPlace
    store.inPlace = null
    if (held) closed(held.name)
    store.focusEntering.set(false)
    store.focusedName.set(null)
  }, [store, closed])

  const dispatchRef = useRef<(event: FocusCameraEvent) => void>(() => {})

  const executeCommand = useCallback(
    (cmd: FocusCameraCommand) => {
      switch (cmd.type) {
        case "clear_enter_fallback":
          clearFallback()
          return

        case "commit_previous":
          if (store.inPlace?.name === cmd.name) closed(cmd.name)
          return

        case "set_rest_zoom":
          store.restZoom = cmd.zoom
          return

        case "clear_rest_zoom":
          store.restZoom = null
          return

        case "set_tools_shut":
          setShut(cmd.shut)
          return

        case "activate_focused": {
          const view = store.get(cmd.name)
          if (!view?.asset) return
          const owner = { name: cmd.name }
          store.inPlace = owner
          stays(cmd.name)
          const activeTakes = takingOf(view)
          const inFlight = activeTakes.length > 0 || Boolean(view.asset.making?.length)
          const hasRendered = Boolean(view.asset.prefixes?.some((version) => !version.failure) || view.asset.sha256)
          const chat = Boolean(store.chatOf(cmd.name))
          const onChat = opensOnChat(view)
          const isTimeline = onChat || hasTimeline(view)
          const words = !hasRendered && !inFlight && !chat && !view.asset.fields?.character && !isTimeline && !onlyFailed(view)
          if (words) {
            store.focusing = cmd.name
            store.ensureDraftForLive(cmd.name)
          } else {
            store.prefetchVersionInputs(cmd.name)
          }
          store.patchUi(cmd.name, {
            here: true,
            hereWords: words || undefined,
            newTimeline: onChat || undefined,
            focusTab: onChat ? "chat" : isTimeline ? "video" : undefined,
          })
          if (!words && !hasRendered && !chat && !isTimeline && activeTakes.length > 0) {
            store.watchTake(cmd.name, activeTakes[activeTakes.length - 1].id, false, true)
          }
          if (store.writeOnOpen === cmd.name && !isTimeline) {
            const openedView = store.get(cmd.name) ?? view
            const number = shownOf(openedView)?.number
            if (number !== undefined) store.editFrom(cmd.name, number)
            else store.openDraft(cmd.name)
          }
          store.writeOnOpen = null
          const nextView = store.get(cmd.name) ?? view
          const pose = store.poseOf(cmd.name)
          const frame = cmd.entering && pose ? bodyBox(nextView, pose) : null
          travelRef.current =
            frame && cmd.token !== null
              ? {
                  owner,
                  body: { x: frame.x, y: frame.y + HEAD, w: frame.w, h: frame.w / aspectOf(nextView) },
                  token: cmd.token,
                  started: false,
                  targetViewport: null,
                }
              : null
          store.focusEntering.set(Boolean(travelRef.current))
          store.focusedName.set(cmd.name)
          return
        }

        case "set_focus_entering":
          store.focusEntering.set(cmd.entering)
          if (!cmd.entering) {
            const focused = store.focusedName.get()
            if (focused) flow.fade.hide(store.idOf(focused) ?? flow.byName(focused)?.id ?? null, 0)
          }
          return

        case "release_focused":
          releaseStoreFocus()
          return

        case "fade_hide":
          flow.fade.hide(store.idOf(cmd.name) ?? flow.byName(cmd.name)?.id ?? null, cmd.durationMs)
          return

        case "fade_show":
          flow.fade.show(cmd.durationMs)
          return

        case "move_viewport": {
          if (cmd.durationMs <= 0 || cmd.token === null) {
            void flow.setViewport(cmd.viewport, { duration: 0, clamp: cmd.clamp })
            return
          }
          const { token, phase, viewport } = cmd
          glide(flow.setViewport(viewport, { duration: cmd.durationMs, clamp: cmd.clamp }), () => {
            if (phase === "enter") {
              dispatchRef.current({ type: "enter_settled", token, targetViewport: viewport })
            } else {
              dispatchRef.current({ type: "home_settled", token })
            }
          })
          return
        }

        case "snap_viewport":
          if (!sameViewport(flow.getViewport(), cmd.viewport)) {
            void flow.setViewport(cmd.viewport, { clamp: cmd.clamp })
          }
          return

        case "schedule_enter_fallback":
          clearFallback()
          fallbackRef.current = setTimeout(() => {
            fallbackRef.current = undefined
            if (unmountedRef.current) return
            const targetViewport = travelRef.current?.token === cmd.token ? travelRef.current.targetViewport : null
            dispatchRef.current({ type: "enter_settled", token: cmd.token, targetViewport })
          }, cmd.delayMs)
          return

        case "save_viewport":
          if (store.projectId) saveViewport(store.projectId, cmd.viewport)
          return
      }
    },
    [store, flow, setShut, clearFallback, releaseStoreFocus, glide, stays, closed],
  )

  const dispatch = useCallback(
    (event: FocusCameraEvent) => {
      const prevHoming = isHomingState(fsmRef.current)
      const step = stepFocusCamera(fsmRef.current, event)
      fsmRef.current = step.next
      const nextHoming = isHomingState(step.next)
      if (nextHoming !== prevHoming) {
        if (!unmountedRef.current) setHomingState(nextHoming)
        showMotion()
      }
      for (const cmd of step.commands) executeCommand(cmd)
    },
    [executeCommand, showMotion],
  )
  dispatchRef.current = dispatch

  const enterFocus = useCallback(
    (room: FocusRoom | null) => {
      const travel = travelRef.current
      const state = fsmRef.current
      if (
        !travel ||
        travel.started ||
        state.kind !== "entering_focus" ||
        state.token !== travel.token ||
        store.inPlace !== travel.owner ||
        !store.focusEntering.get()
      ) {
        return
      }
      const pane = stage.current?.querySelector(".canvas-root")?.getBoundingClientRect() ?? null
      const targetViewport = computeFocusViewport(room, pane, travel.body)
      travel.started = true
      travel.targetViewport = targetViewport
      dispatch({
        type: "room_measured",
        token: travel.token,
        targetViewport,
        durationMs: focusMs(),
      })
    },
    [store, stage, dispatch],
  )

  /** Focus one asset while preserving Wander's camera and palette state. */
  const writeHere = useCallback(
    (name: string, options?: { immediate?: boolean }) => {
      closing.current = null
      if (store.inPlace?.name === name) return
      const view = store.get(name)
      if (!view?.asset || view.ui.draftName !== undefined) return
      const hasTravel = !options?.immediate && Boolean(store.poseOf(name))
      dispatch({
        type: "enter_focus",
        name,
        currentViewport: flow.getViewport(),
        currentToolsShut: shutNow.current,
        token: ++tokenRef.current,
        hasTravel,
      })
    },
    [store, flow, dispatch],
  )

  const openHere = useCallback(
    (name: string) => {
      const view = store.get(name)
      if (!view?.asset || view.ui.draftName !== undefined) return
      writeHere(name)
      navigate(to(focusedAssetPath(name)))
    },
    [store, writeHere, navigate, to],
  )

  const stopWriting = useCallback(() => {
    if (isFocusedOrEntering(fsmRef.current)) {
      dispatch({
        type: "leave_focus",
        token: ++tokenRef.current,
        durationMs: focusMs(),
      })
      return
    }
    // Defensive cleanup if store focus flags were mutated outside the FSM while already in wander.
    if (isHomingState(fsmRef.current) || (!store.inPlace && !store.focusedName.get())) return
    clearFallback()
    releaseStoreFocus()
    store.restZoom = null
    flow.fade.show(0)
  }, [store, flow, dispatch, clearFallback, releaseStoreFocus])

  /** The view before this one in the project, and how far back in the browser's history. */
  const before = useCallback(() => viewBefore(trail.get(), location.pathname, to(), (step) => store.nameAt(step)), [store, to])

  const leaveHere = useCallback(() => {
    const name = store.inPlace?.name ?? store.focusedName.get()
    if (!name) return
    closing.current = visits.get()
    pendingRenameTo.current = null
    stopWriting()
    navigate(to())
  }, [store, navigate, stopWriting, to])

  /** To the view this one was opened from, as the browser's own Back goes. With none in this project, to the canvas. */
  const goBack = useCallback(() => {
    // Asked again before the browser has gone, it isn't a step more.
    if (left.current === visits.get()) return
    const at = before()
    if (at) {
      left.current = visits.get()
      navigate(-at.by)
    }
    else if (store.inPlace || store.focusedName.get()) leaveHere()
    else navigate(to(), { replace: true })
  }, [before, navigate, store, leaveHere, to])

  /** The address names a box that isn't there: renamed since, its address is put right; gone back to, it's passed over. */
  const missing = useCallback(() => {
    const now = store.nameAt({ path: "", box: boxHere() })
    if (now !== undefined) navigate(to(focusedAssetPath(now)), { replace: true })
    else if (cameBack()) goBack()
    else leaveHere()
  }, [store, navigate, to, goBack, leaveHere])

  const hereRenamed = useCallback(
    (name: string) => {
      dispatch({ type: "rename_focused", to: name })
      pendingRenameTo.current = name
      navigate(to(focusedAssetPath(name)), { replace: true })
    },
    [dispatch, navigate, to],
  )

  const enterAddressed = useCallback(
    (name: string) => {
      const current = openedNow.current
      if (!current || current !== name || closing.current === visits.get()) return
      // React may still draw a box whose address has gone on already.
      if (decodeURIComponent(location.pathname.split("/nodes/")[1] ?? "") !== name) return
      const opens = store.inPlace?.name !== name
      writeHere(name)
      const id = store.idOf(name)
      if (id) showsBox(id)
      if (opens && cameBack()) store.asLeft(name)
    },
    [store, writeHere],
  )

  // If the store clears focus externally (e.g. deleted card or detach), reconcile the FSM and restore tools/camera.
  useEffect(() => {
    if (store.focusedName.get() === null && isFocusedOrEntering(fsmRef.current)) stopWriting()
  }, [store, focusedName, stopWriting])

  // The address says which box is being worked on, so a reload or Back finds it, and anything else leaves it.
  useEffect(() => {
    const current = openedNow.current
    if (!current) stopWriting()
  }, [opened, stopWriting])

  // Reset FSM on real project switch (idA -> idB or idA -> null), while preserving state across first-drop adoption (null -> id).
  const prevProjectId = useRef(projectId)
  useEffect(() => {
    const previous = prevProjectId.current
    prevProjectId.current = projectId
    if (previous !== null && projectId !== previous) {
      tokenRef.current += 1
      closing.current = null
      pendingRenameTo.current = null
      aim.current = null
      travelRef.current = null
      dispatch({ type: "reset" })
    }
  }, [projectId, dispatch])

  // Clean up all timers and invalidate in-flight animation callbacks on unmount.
  useEffect(() => {
    unmountedRef.current = false
    return () => {
      unmountedRef.current = true
      tokenRef.current += 1
      clearFallback()
      travelRef.current = null
      aim.current = null
      fsmRef.current = INITIAL_FOCUS_CAMERA_STATE
    }
  }, [clearFallback])

  const aimed = useCallback(() => aim.current ?? flow.getViewport(), [flow])
  // A hand's pan or zoom on the canvas moves the camera out from under an aim; a press on the zoom buttons doesn't.
  useEffect(() => {
    const container = stage.current
    if (!container) return
    const drop = (event: Event) => {
      if (event.target instanceof Element && event.target.closest(".canvas-root")) aim.current = null
    }
    container.addEventListener("wheel", drop, { passive: true, capture: true })
    container.addEventListener("pointerdown", drop, { passive: true, capture: true })
    return () => {
      container.removeEventListener("wheel", drop, { capture: true })
      container.removeEventListener("pointerdown", drop, { capture: true })
    }
  }, [stage])

  /** Zoom to `zoom` about the middle of what's visible, as a fit moves. Worked on where it stands, a box then stays where this puts it. */
  const zoomTo = useCallback(
    (zoom: number) => {
      if (store.focusedName.get()) {
        store.ports.focusZoomTo?.(zoom)
        return
      }
      if (isHomingState(fsmRef.current)) dispatch({ type: "interrupt_homing" })
      const pane = stage.current?.querySelector(".canvas-root")?.getBoundingClientRect()
      if (!pane) return
      const from = aimed()
      const targetZoom = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, zoom))
      const { left, right } = seen()
      const [x, y] = [(left + right) / 2 - pane.left, pane.height / 2]
      const view = { x: x - ((x - from.x) * targetZoom) / from.zoom, y: y - ((y - from.y) * targetZoom) / from.zoom, zoom: targetZoom }
      // The aim lasts until its glide lands, however late its frames come (cl-1027), not for a fixed time.
      aim.current = view
      if (store.inPlace) store.inPlace.moved = true
      const move = flow.setViewport(view, { duration: HERE_MS })
      glide(move)
      void move.then(() => {
        if (aim.current === view) aim.current = null
      })
    },
    [flow, store, stage, aimed, glide, dispatch],
  )

  const zoomBy = useCallback(
    (by: 1 | -1) => {
      if (store.focusedName.get()) {
        store.ports.focusZoomBy?.(by)
        return
      }
      zoomTo(stepZoom(aimed().zoom, by))
    },
    [store, aimed, zoomTo],
  )

  /** Everything; a box worked on, it and what's under it as they were drawn in. */
  const fit = useCallback(() => {
    if (store.focusedName.get()) {
      store.ports.focusFit?.()
      return
    }
    if (isHomingState(fsmRef.current)) dispatch({ type: "interrupt_homing" })
    aim.current = null
    glide(flow.fitView({ ...fitOver(), duration: HERE_MS }))
  }, [flow, store, glide, dispatch])

  /** What's selected, else the box worked on. */
  const fitSelected = useCallback(() => {
    if (store.focusedName.get()) {
      store.ports.focusFit?.()
      return
    }
    const nodes = flow.getNodes().filter((node) => node.selected)
    if (!nodes.length) return fit()
    if (isHomingState(fsmRef.current)) dispatch({ type: "interrupt_homing" })
    aim.current = null
    glide(flow.fitView({ ...fitOver(), maxZoom: 2.5, pruneOutliers: false, bounds: nodes.map((node) => node.bounds), duration: HERE_MS }))
  }, [flow, store, fit, glide, dispatch])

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

  const onCameraMoveStart = useCallback(() => {
    motion.current.hand = true
    showMotion()
  }, [showMotion])

  const onCameraMoveEnd = useCallback(() => {
    // A programmed glide is counted separately from the hand's camera movement.
    motion.current.hand = false
    showMotion()
  }, [showMotion])

  const isHoming = useCallback(() => isHomingState(fsmRef.current), [])
  const isInVisit = useCallback(() => fsmRef.current.kind !== "wander", [])

  return {
    homing,
    isHoming,
    isInVisit,
    pendingRenameTo,
    onCameraMoveStart,
    onCameraMoveEnd,
    writeHere,
    openHere,
    stopWriting,
    leaveHere,
    before,
    goBack,
    missing,
    hereRenamed,
    enterFocus,
    enterAddressed,
    zoomTo,
    zoomBy,
    fit,
    fitSelected,
    zoomItems,
  }
}

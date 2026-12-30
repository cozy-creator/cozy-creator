// Canvas viewport & selection persistence, initial fit/recovery, and board attachment (#4650 §3.1).
import { useCallback, useEffect, useRef, useState } from "react"
import type { NavigateFunction } from "react-router-dom"
import type { ProjectViewPatch } from "../../api/calcifer"
import { ApiError, type Client } from "../../api/client"
import type { Outbox } from "../../api/outbox"
import { loadViewport, saveSelection, saveViewport } from "../../app/view"
import { here } from "../../ui/inPlace"
import type { Board } from "../board/Board"
import { shouldRecoverViewport, type Viewport } from "../board/Camera"
import type { CanvasStore, ElementNode } from "../CanvasStore"
import { leadsTo } from "../RunFace"
import { fitOver } from "./useFocusCameraController"

export interface UseViewportPersistenceOptions {
  client: Client
  outbox: Outbox
  store: CanvasStore
  flow: Board
  projectId: string | null
  opened: string | undefined
  navigate: NavigateFunction
  to: (tail?: string) => string
  onCameraMoveEnd: () => void
  isInVisit: () => boolean
  onFirstDraw: () => void
}

export interface ViewportPersistence {
  keepView: (patch: ProjectViewPatch) => void
  keepViewport: (id: string, viewport: Viewport) => void
  onMoveEnd: (_: unknown, viewport: Viewport) => void
  selectionChanged: (value: { nodes: readonly ElementNode[] }) => void
  /** The canvas is where it's first looked at, with its boxes on it. */
  settled: boolean
}

export function useViewportPersistence({
  client,
  outbox,
  store,
  flow,
  projectId,
  opened,
  navigate,
  to,
  onCameraMoveEnd,
  isInVisit,
  onFirstDraw,
}: UseViewportPersistenceOptions): ViewportPersistence {
  const [saved] = useState(() => loadViewport(projectId))
  const [openedOn] = useState(projectId)
  const openedNow = useRef(opened)
  openedNow.current = opened
  const [settled, setSettled] = useState(false)
  const settling = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)

  const clearSelectionTimer = useCallback(() => {
    clearTimeout(settling.current)
    settling.current = undefined
  }, [])

  // Tear down debounced selection save timer on unmount.
  useEffect(() => clearSelectionTimer, [clearSelectionTimer])

  // Clear pending selection save timer on real project switch (preserve across first-drop null -> id adoption).
  const prevProjectId = useRef(projectId)
  useEffect(() => {
    const previous = prevProjectId.current
    prevProjectId.current = projectId
    if (previous !== null && projectId !== previous) clearSelectionTimer()
  }, [projectId, clearSelectionTimer])

  const keepView = useCallback(
    (patch: ProjectViewPatch) => {
      const id = store.projectId
      if (!id) return
      outbox.add({
        project: id,
        // Each field of it replaces what's saved: only the latest of a field goes.
        view: `${id} ${Object.keys(patch).sort().join(",")}`,
        send: (once, action) => client.patchProjectView(id, patch, { once, action }),
        refused: (error) => {
          if (!(error instanceof ApiError && error.body.code === "project_locked")) here("Couldn't save the canvas view", error)
        },
      })
    },
    [client, outbox, store],
  )

  const keepViewport = useCallback(
    (id: string, viewport: Viewport) => {
      if (saveViewport(id, viewport)) keepView({ viewport })
    },
    [keepView],
  )

  const onMoveEnd = useCallback(
    (_: unknown, viewport: Viewport) => {
      onCameraMoveEnd()
      if (store.focusedName.get() || isInVisit()) return
      if (store.projectId) keepViewport(store.projectId, viewport)
    },
    [store, keepViewport, onCameraMoveEnd, isInVisit],
  )

  const selectionChanged = useCallback(
    ({ nodes }: { nodes: readonly ElementNode[] }) => {
      const names = nodes.map((node) => node.data.name)
      store.select(names)
      clearSelectionTimer()
      settling.current = setTimeout(() => {
        settling.current = undefined
        if (store.projectId && saveSelection(store.projectId, names)) keepView({ selection: names })
      }, 200)
    },
    [store, keepView, clearSelectionTimer],
  )

  useEffect(() => {
    // A project opened here for the first time is fitted, once. Either way the viewport is kept, so a reload finds it.
    // A project with no rows has nothing to fit at its first read: its first placing is what to look at.
    let fitted = false
    let disposed = false
    const settle = () => {
      fitted = true
      setSettled(true)
    }
    const fitOnce = async () => {
      if (disposed || fitted || !store.projectId || store.focusedName.get() || openedNow.current) return
      const nodes = flow.getNodes()
      if (saved) {
        if (!nodes.length) {
          if (store.hasRead) fitted = true
          return
        }
        const rect = flow.getRect()
        if (!rect || rect.width <= 0 || rect.height <= 0) return
        if (
          !shouldRecoverViewport({
            viewport: flow.getViewport(),
            bounds: nodes.map((node) => node.bounds),
            rectWidth: rect.width,
            rectHeight: rect.height,
            padding: fitOver().padding,
          })
        ) {
          return settle()
        }
      }
      if (openedOn && !(await flow.fitView(fitOver()))) return
      if (disposed) return
      settle()
      if (store.projectId) keepViewport(store.projectId, flow.getViewport())
    }
    const unbindPorts = store.bindPorts({
      onFirstRead: async () => {
        if (flow.getNodes().length || !store.projectId) return fitOnce()
      },
      onPlaced: fitOnce,
      askMachine: () => navigate(to("machines")),
      showWaited: (machine, on) => navigate(to(leadsTo({ machine, on }))),
      rent: () => navigate(to("machines")),
    })
    const stopDrawn = flow.subscribeDrawn(() => {
      if (flow.hasDrawn) {
        onFirstDraw()
        void fitOnce()
      }
    })
    store.attach(flow)
    return () => {
      disposed = true
      unbindPorts()
      stopDrawn()
      store.detach()
    }
  }, [store, flow, saved, openedOn, navigate, to, keepViewport, onFirstDraw])

  return { keepView, keepViewport, onMoveEnd, selectionChanged, settled }
}

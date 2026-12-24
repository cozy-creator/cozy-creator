// Predictive focus model warming: tells Calcifer which box is focused (or none) in strict sequential order (#4650 §3.1).
import { useEffect, useRef } from "react"
import type { Client } from "../../api/client"
import { useSignal } from "../../ui/signal"
import type { CanvasStore } from "../CanvasStore"

export interface UseFocusPrefetcherOptions {
  client: Client
  store: CanvasStore
  projectId: string | null
  active: boolean
  focusedName: string | null
}

export function useFocusPrefetcher({
  client,
  store,
  projectId,
  active,
  focusedName,
}: UseFocusPrefetcherOptions): void {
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
      if (focusSeq.current === seq && focusAbort.current === controller) focusAbort.current = null
    })
  }, [client, store, projectId, active, servedBoxName])

  // Abort in-flight focus warming and clear server focus state on unmount.
  useEffect(
    () => () => {
      const prev = sentFocus.current
      focusSeq.current++
      focusAbort.current?.abort()
      focusAbort.current = null
      if (prev) {
        sentFocus.current = null
        void focusChain.current.then(() => client.focus(prev.id, null).catch(() => {}))
      }
    },
    [client],
  )
}

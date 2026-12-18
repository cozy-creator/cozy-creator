import { createContext, useCallback, useContext, useSyncExternalStore } from "react"
import type { CanvasStore, NodeRecord } from "./CanvasStore"
import type { NodeDraftState } from "./draftTakes"

const Context = createContext<CanvasStore | null>(null)
export const CanvasStoreProvider = Context.Provider

export function useCanvasStore(): CanvasStore {
  const store = useContext(Context)
  if (!store) throw new Error("no canvas store")
  return store
}

/** One element's canonical `NodeRecord`: a card re-renders when its own name is notified, and for nothing else. */
export function useElement(name: string): NodeRecord | undefined {
  const store = useCanvasStore()
  const subscribe = useCallback((listener: () => void) => store.subscribe(name, listener), [store, name])
  return useSyncExternalStore(subscribe, () => store.get(name))
}

/** One element's immutable multi-draft state (`cl-1406`), subscribing cleanly to draft create/switch/discard/background updates. */
export function useDraftTakes(name: string): NodeDraftState {
  const store = useCanvasStore()
  const subscribe = useCallback((listener: () => void) => store.subscribe(name, listener), [store, name])
  return useSyncExternalStore(subscribe, () => store.draftStateOf(name))
}

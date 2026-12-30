import { TAB } from "../api/transport"
import type { By } from "../api/calcifer"
import { Icon } from "../ui/Icon"
import { useSignal } from "../ui/signal"
import { useCanvasStore } from "./context"
import { RecentlyDeleted } from "./RecentlyDeleted"

const MAC = /Mac|iPhone|iPad/.test(navigator.platform)
const UNDO_KEY = MAC ? "⌘Z" : "Ctrl+Z"
const REDO_KEY = MAC ? "⇧⌘Z" : "Ctrl+Shift+Z"

/** Who made it, as a person says it. */
function said(by?: By): string {
  if (!by) return "this tab"
  if (by.via === "page") return by.client === TAB ? "this tab" : "another tab"
  if (by.via === "cli") return "the CLI"
  if (by.via === "chat") return `the chat ${by.client}`
  return by.client ?? "the API"
}

/** Undo and Redo of the project's history, with the shared file picker beside them. */
export function HistoryControls({ onAddFiles }: { onAddFiles: () => void }) {
  const store = useCanvasStore()
  const { history } = store
  useSignal(history.moved)
  useSignal(history.entries)
  const focusedName = useSignal(store.focusedName)
  const scope = store.activeHistoryScope()
  const undo = history.nextUndo(scope)
  const redo = history.nextRedo(scope)
  const emptyUndo = focusedName ? `Nothing to undo in ${focusedName}` : "Nothing to undo on canvas"
  const emptyRedo = focusedName ? `Nothing to redo in ${focusedName}` : "Nothing to redo on canvas"

  return (
    <div className="history">
      <button type="button" className="tb" aria-label="Undo" title={undo ? `Undo: ${undo.words}, by ${said(undo.by)} (${UNDO_KEY})` : emptyUndo} disabled={!undo} onClick={() => store.undo()}>
        <Icon name="undo" />
      </button>
      <button type="button" className="tb" aria-label="Redo" title={redo ? `Redo: ${redo.words} (${REDO_KEY})` : emptyRedo} disabled={!redo} onClick={() => store.redo()}>
        <Icon name="redo" />
      </button>
      <RecentlyDeleted />
      <button type="button" className="tb" aria-label="Import files" title="Import files" onClick={onAddFiles}>
        <Icon name="upload" />
      </button>
    </div>
  )
}

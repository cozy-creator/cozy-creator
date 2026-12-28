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
  const undo = history.nextUndo()
  const redo = history.nextRedo()

  return (
    <div className="history">
      <button type="button" className="tb" aria-label="Undo" title={undo ? `Undo: ${undo.words}, by ${said(undo.by)} (${UNDO_KEY})` : "Nothing to undo"} disabled={!undo} onClick={() => store.undo()}>
        <Icon name="undo" />
      </button>
      <button type="button" className="tb" aria-label="Redo" title={redo ? `Redo: ${redo.words} (${REDO_KEY})` : "Nothing to redo"} disabled={!redo} onClick={() => store.redo()}>
        <Icon name="redo" />
      </button>
      <RecentlyDeleted />
      <button type="button" className="tb" aria-label="Import files" title="Import files" onClick={onAddFiles}>
        <Icon name="upload" />
      </button>
    </div>
  )
}

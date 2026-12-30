import { TAB } from "../api/transport"
import type { By } from "../api/calcifer"
import { Icon } from "../ui/Icon"
import { useSignal } from "../ui/signal"
import { useCanvasStore } from "./context"
import { RecentlyDeleted } from "./RecentlyDeleted"

const MAC = /Mac|iPhone|iPad/.test(navigator.platform)
const UNDO_KEY = MAC ? "⌘Z" : "Ctrl+Z"
const REDO_KEY = MAC ? "⇧⌘Z" : "Ctrl+Shift+Z"

/** Who made it, where that wasn't this tab. */
function said(by?: By): string {
  if (!by || (by.via === "page" && by.client === TAB)) return ""
  if (by.via === "page") return ", in another tab"
  if (by.via === "cli") return ", on the command line"
  if (by.via === "chat") return `, by the chat ${by.client}`
  return `, by ${by.client ?? "another program"}`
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
      <button type="button" className="tb" aria-label="Undo" title={undo ? `Undo: ${undo.words}${said(undo.by)} (${UNDO_KEY})` : emptyUndo} disabled={!undo} onClick={() => store.undo()}>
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

import { useState } from "react"
import { useSignal } from "../ui/signal"
import { useCanvasStore } from "./context"
import { modelLabel } from "./palette"
import { CloseInPlace } from "./RenderOnNew"
import type { NodeRecord } from "./state"

/** Boxes whose line was closed, until the page is loaded again. */
const shut = new Set<string>()

/** Under a box that makes a new video from the one clip its words mention: what changes the clip itself, a click away. It switches nothing by itself, as a
 *  new scene with a clip's person is just as right. */
export function ClipLine({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  useSignal(store.tools)
  const [, closed] = useState(0)
  const editor = store.clipEditorOf(name)
  if (!editor || shut.has(view.id)) return null
  const { tool, first } = editor
  return (
    <div className="status clip-line canvas-control" role="group" aria-label="Change this clip">
      <p>
        To change this clip itself, use {modelLabel(tool)}.{first !== undefined && ` It edits the first ${first} s.`}
      </p>
      <button type="button" className="tb canvas-control" onClick={() => void store.setTool(name, tool.id)}>
        Use {modelLabel(tool)}
      </button>
      <CloseInPlace
        onClose={() => {
          shut.add(view.id)
          closed((count) => count + 1)
        }}
      />
    </div>
  )
}

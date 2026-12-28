import { useState } from "react"
import { clipLineShut, shutClipLine } from "../app/view"
import { useSignal } from "../ui/signal"
import { useCanvasStore } from "./context"
import { modelLabel } from "./palette"
import { CloseInPlace } from "./RenderOnNew"
import type { NodeRecord } from "./state"

/** Under a box that makes a new video from the one clip its words mention: what changes the clip itself, a click away (cl-1887). Closed, it stays
 *  away from this box: a new scene with a clip's person is just as right. */
export function ClipLine({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  useSignal(store.tools)
  const [, closed] = useState(0)
  const box = view.asset?.id
  const editor = store.clipEditorOf(name)
  if (!editor || !box || !store.projectId || clipLineShut(store.projectId, box)) return null
  const { tool, first } = editor
  return (
    <div className="status clip-line canvas-control" role="group" aria-label="Change this clip">
      <p>
        To change this clip itself, use {modelLabel(tool)}.{first !== undefined && ` It edits the first ${first} s.`}
      </p>
      <button type="button" className="tb canvas-control" onClick={() => store.setTool(name, tool.id)}>
        Use {modelLabel(tool)}
      </button>
      <CloseInPlace
        onClose={() => {
          shutClipLine(store.projectId!, box)
          closed((count) => count + 1)
        }}
      />
    </div>
  )
}

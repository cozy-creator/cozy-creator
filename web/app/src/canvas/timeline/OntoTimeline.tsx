import { useCanvasStore } from "../context"
import { useRewrite } from "../EnhancedPromptDrawer"
import type { NodeRecord } from "../state"
import { timelineFromWords } from "./opens"

/** Puts a box's own words on its timeline, as its first shot. */
export function OntoTimeline({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  const { entry } = useRewrite(name, view)
  return (
    <button
      type="button"
      className="tb"
      title="Makes the first shot of a timeline out of this prompt, its length and its pictures"
      onClick={() => {
        void store.save(name)
        void store.setFields(name, timelineFromWords(view, entry?.inferred_params ?? {}))
      }}
    >
      Timeline
    </button>
  )
}

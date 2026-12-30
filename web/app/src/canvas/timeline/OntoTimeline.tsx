import { useCanvasStore } from "../context"
import { useRewrite } from "../EnhancedPromptDrawer"
import type { NodeRecord } from "../state"
import { isNewVideo, timelineFromWords } from "./opens"

/** Puts a box's own words on its timeline, as its first shot; an empty box gets an empty timeline. */
export function OntoTimeline({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  const { entry } = useRewrite(name, view)
  const empty = isNewVideo(view)
  return (
    <button
      type="button"
      className="tb onto-timeline"
      title={empty ? "Shots, sound and a second track in this box" : "Makes the first shot of a timeline out of this prompt, its length and its pictures"}
      onClick={() => {
        if (empty) return store.patchUi(name, { newTimeline: true })
        void store.save(name)
        void store.setFields(name, timelineFromWords(view, entry?.inferred_params ?? {}))
      }}
    >
      Put on a timeline
    </button>
  )
}

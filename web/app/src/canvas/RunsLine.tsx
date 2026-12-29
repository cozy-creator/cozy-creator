import { useSignal } from "../ui/signal"
import { useCanvasStore } from "./context"
import type { NodeRecord } from "./state"
import { listed } from "./text"

/** Under a box: what its words are taken for, where they don't say it themselves. A clip that's only mentioned is a reference for a new video, and one
 *  click has the clip itself changed instead. */
export function RunsLine({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  useSignal(store.tools)
  const refused = view.asset?.runs?.refused
  const elsewhere = store.runsElsewhere(name)
  const taken = store.wordsTakenFor(name)
  if (!refused && !elsewhere && !taken) return null
  return (
    <div className="status runs-line canvas-control" role="group" aria-label="What this renders">
      {refused ? <p role="alert">{refused}</p> : elsewhere ? <p>{elsewhere.keyword} runs with {elsewhere.by}.</p> : (
        <>
          <p>Makes a new video, with {listed(taken!.clips.map((clip) => `<${clip}>`))} as {taken!.clips.length > 1 ? "references" : "a reference"}.</p>
          {taken!.change && (
            <button type="button" className="tb canvas-control" onClick={() => store.changeClip(name)}>
              Change this clip
            </button>
          )}
        </>
      )}
    </div>
  )
}

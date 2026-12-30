import { ApiError, type Client } from "../../api/client"
import type { ErrorBody, VersionPrefix } from "../../api/calcifer"
import { exporting, tookBack } from "../../api/moving"
import { here } from "../../ui/inPlace"
import { signal } from "../../ui/signal"
import type { CanvasStore, NodeId } from "../CanvasStore"
import { isRenderAsked } from "../state"
import { type Film, filmOf, leftOut, lookOf } from "./model"

/** The Timelines whose film is being exported. */
export const exports = signal<ReadonlySet<NodeId>>(new Set())

const hold = (id: NodeId, on: boolean) => exports.set(new Set([...exports.get()].filter((held) => held !== id).concat(on ? [id] : [])))

/** The film of Timeline `id` as it is now, once it's put together. Refused with why there's none. */
function filmNow(store: CanvasStore, id: NodeId, signal: AbortSignal): Promise<Film> {
  return new Promise((done, refused) => {
    let joins = 0
    let look: string | undefined
    let over = false
    let off = () => {}
    const end = (act: () => void) => {
      if (over) return
      over = true
      off()
      signal.removeEventListener("abort", stopped)
      act()
    }
    const stopped = () => end(() => refused(signal.reason))
    const join = () => {
      joins++
      const name = store.getById(id)?.localName
      if (name) store.join(name, (error) => end(() => refused(error)))
    }
    const see = () => {
      const rec = store.getById(id)
      const asset = rec?.asset
      if (!rec || !asset?.timeline) return end(() => refused(new Error("The Timeline was deleted")))
      if (isRenderAsked(rec) || rec.ui.queued || asset.standing === "making") return
      // What was joined is the cut the project had by then. It may have been changed since: this is still the film that was asked for.
      look ??= lookOf(asset.timeline)
      const film = filmOf(asset, look)
      if (film?.main.absent) return end(() => refused(new Error(film.main.machine ? `Its file is on ${film.main.machine}` : "Its file is on another computer")))
      if (film) return end(() => done(film))
      const why = asset.prefixes?.at(-1)?.failure ?? asset.failure
      if (why) return end(() => refused(why))
      if (look !== lookOf(asset.timeline)) return
      if (joins < 2) return join()
      // Calcifer makes no film, and says no more, where not one clip can be used.
      end(() => refused(new Error("None of its clips can be used")))
    }
    signal.addEventListener("abort", stopped)
    off = store.sceneRevision.subscribe(see)
    // Joined first, whatever stands already: what's changed on the page may still be on its way to the project.
    join()
  })
}

/** Saves the film of Timeline `name` as it is now. It goes on whatever's shut meanwhile, has its row in this computer's queue, and ends in the
 *  file or in why there's none. `film`: one that's there already. */
export async function exportFilm(store: CanvasStore, client: Client, name: string, film?: VersionPrefix): Promise<void> {
  const id = store.idOf(name)
  const project = store.projectId
  if (!id || !project || exports.get().has(id)) return
  const now = () => store.getById(id)?.localName ?? name
  const save = ({ main }: VersionPrefix) => main && client.download(client.file(project, main.path), now())
  if (film?.main && !film.main.absent) return void save(film)
  hold(id, true)
  try {
    const made = await exporting(name, project, store.signal, (signal) => filmNow(store, id, signal))
    save(made)
    // Nobody could know of these before it was put together.
    const without = leftOut(made, store.getById(id)!.asset!)
    if (without.length) here(`${now()} is saved. ${without.join(". ")}`, undefined, { project })
  } catch (error) {
    if (tookBack(error)) return
    const why = store.signal.aborted ? new Error("Its project was closed before that") : error instanceof Error ? error : new ApiError(0, error as ErrorBody)
    here(`${now()} wasn't exported`, why, { project })
  } finally {
    hold(id, false)
  }
}

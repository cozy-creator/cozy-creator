import { ApiError, type Client } from "../../api/client"
import type { ErrorBody, MainFile, VersionPrefix } from "../../api/calcifer"
import { exporting, tookBack } from "../../api/moving"
import { here } from "../../ui/inPlace"
import { signal } from "../../ui/signal"
import type { CanvasStore, NodeId } from "../CanvasStore"
import { isRenderAsked, sentFieldsOf } from "../state"
import { type Film, filmOf, leftOut, lookOf } from "./model"

/** The Timelines whose film is being exported, each with how that film looks (`lookOf`) once that's known. */
export const exports = signal<ReadonlyMap<NodeId, string | undefined>>(new Map())

const hold = (id: NodeId, look?: string) => exports.set(new Map(exports.get()).set(id, look))
const over = (id: NodeId) => exports.set(new Map([...exports.get()].filter(([held]) => held !== id)))

/** Whether an export is putting together the very cut that Timeline `name` has now: joined once more it would be there twice. */
export function isJoining(store: CanvasStore, name: string): boolean {
  const rec = store.get(name)
  return Boolean(rec && exports.get().get(rec.id) === lookOf(rec.asset?.timeline))
}

const elsewhere = ({ machine }: MainFile) => new Error(machine ? `Its file is on ${machine}` : "Its file is on another computer")

/** The film of Timeline `id` that looks like `look`, once it's put together: the cut it had as that was asked for. With no `look` a change was
 *  still being saved then, and it's the cut the project has once it's saved. Refused with why there's none. */
function filmNow(store: CanvasStore, id: NodeId, look: string | undefined, signal: AbortSignal): Promise<Film> {
  return new Promise((done, refused) => {
    let joins = 0
    let ended = false
    let off = () => {}
    const end = (act: () => void) => {
      if (ended) return
      ended = true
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
      if (look === undefined) {
        // Calcifer's answer to the join holds what was saved before it.
        if (isRenderAsked(rec) || sentFieldsOf(rec)) return
        look = lookOf(asset.timeline)
        hold(id, look)
      }
      // It's there as soon as it's made, though a later cut may be on its way by then.
      const film = filmOf(asset, look)
      if (film && !film.main.absent) return end(() => done(film))
      if (isRenderAsked(rec) || rec.ui.queued || asset.standing === "making") return
      // Calcifer joins the cut a Timeline has: the one before it comes no more.
      const changed = look !== lookOf(asset.timeline)
      // Its film may be on another computer: put together here first.
      if (!joins && !changed) return join()
      if (film) return end(() => refused(elsewhere(film.main)))
      if (changed) return end(() => refused(new Error("It was changed before this film was put together. Export it again")))
      const why = asset.prefixes?.at(-1)?.failure ?? asset.failure
      if (why) return end(() => refused(why))
      if (joins < 2) return join()
      // Calcifer makes no film, and says no more, where not one clip can be used.
      end(() => refused(new Error("None of its clips can be used")))
    }
    signal.addEventListener("abort", stopped)
    off = store.sceneRevision.subscribe(see)
    // What's still being saved is saved before the join. A cut that's known may be on its way to a film already.
    if (look === undefined) join()
    else see()
  })
}

/** Saves `film`, or puts the film of Timeline `name` together that looks like `look` (`filmNow`) and saves that. It goes on whatever's shut
 *  meanwhile, has its row in this computer's queue, and ends in the file or in why there's none. */
export async function exportFilm(store: CanvasStore, client: Client, name: string, { film, look }: { film?: VersionPrefix; look?: string }): Promise<void> {
  const id = store.idOf(name)
  const project = store.projectId
  if (!id || !project || exports.get().has(id)) return
  const now = () => store.getById(id)?.localName ?? name
  const save = ({ main }: VersionPrefix) => main && client.download(client.file(project, main.path), now())
  if (film?.main) return film.main.absent ? here(`${now()} wasn't exported`, elsewhere(film.main), { project }) : void save(film)
  hold(id, look)
  try {
    const made = await exporting(name, project, store.signal, (signal) => filmNow(store, id, look, signal))
    save(made)
    // Nobody could know of these before it was put together.
    const without = leftOut(made, store.getById(id)!.asset!)
    if (without.length) here(`${now()} is saved. ${without.join(". ")}`, undefined, { project })
  } catch (error) {
    // Said whatever's open by now, and with no name out of a project that may be locked.
    if (store.signal.aborted) return here("A film wasn't exported: its project was closed before it was put together", undefined, { project: "" })
    if (tookBack(error)) return
    here(`${now()} wasn't exported`, error instanceof Error ? error : new ApiError(0, error as ErrorBody), { project })
  } finally {
    over(id)
  }
}

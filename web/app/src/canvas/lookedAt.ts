import type { At } from "./assistant"
import type { CanvasStore } from "./CanvasStore"
import { isDraftMode, shownOf, takingOf, viewedFailedVersion, watched } from "./shown"
import type { NodeRecord } from "./state"
import { versionIn } from "./versions"

/** Which take of `view` is on screen, by its id. */
function takeOf(store: CanvasStore, view: NodeRecord): string | undefined {
  const watch = watched(view)
  if (isDraftMode(view) && !watch) return store.draftStateOf(view.localName).activeDraftId || undefined
  const number = watch ? (watch.number ?? takingOf(view).find((take) => take.id === watch.id)?.number) : (viewedFailedVersion(view)?.number ?? shownOf(view)?.number)
  return watch?.id || (number === undefined ? undefined : versionIn(view.asset, number)?.id) || undefined
}

/** What somebody has before them as they write to the assistant: the box in Focus, its take on screen and the clip picked on its Timeline; on the
 *  canvas, what's selected there. */
export function lookedAt(store: CanvasStore, selected: readonly string[]): At | undefined {
  const idOf = (name: string | null | undefined) => (name ? store.get(name)?.asset?.id : undefined) || undefined
  const focused = store.focusedName.get()
  const view = focused || selected.length === 1 ? store.get(focused ?? selected[0]!) : undefined
  const box = view?.asset?.id
  if (view && box) {
    const take = takeOf(store, view)
    const clip = focused ? idOf(store.clipPicked.get()) : undefined
    return { box, ...(take && { take }), ...(clip && { selected: [clip] }) }
  }
  const ids = focused ? [] : selected.flatMap((name) => idOf(name) ?? [])
  return ids.length > 1 ? { selected: ids } : undefined
}

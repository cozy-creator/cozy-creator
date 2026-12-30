import type { IconName } from "../ui/Icon"
import type { At } from "./assistant"
import type { CanvasStore } from "./CanvasStore"
import { isDraftMode, shownOf, takingOf, viewedFailedVersion, watched } from "./shown"
import type { NodeRecord } from "./state"
import { versionIn } from "./versions"

/** What somebody has before them: how the assistant is told of it, and as the line over its field says it. */
export interface LookedAt {
  readonly at: At
  readonly words: string
  readonly icon?: IconName
}

export const KIND_ICONS: Partial<Record<string, IconName>> = { image: "picture", video: "video", audio: "sound", text: "edit" }

/** Which take of `view` is on screen, by its id. */
function takeOf(store: CanvasStore, view: NodeRecord): { id?: string; words?: string } {
  const watch = watched(view)
  const draft = isDraftMode(view) && !watch ? store.draftStateOf(view.localName).activeDraftId : null
  if (draft) return { id: draft, words: "draft" }
  if (isDraftMode(view) && !watch) return {}
  const number = watch ? (watch.number ?? takingOf(view).find((take) => take.id === watch.id)?.number) : (viewedFailedVersion(view)?.number ?? shownOf(view)?.number)
  const id = watch?.id ?? (number === undefined ? undefined : versionIn(view.asset, number)?.id)
  return { id: id || undefined, words: number === undefined ? undefined : `take ${number}` }
}

function boxAt(store: CanvasStore, view: NodeRecord | undefined): LookedAt | null {
  if (!view?.asset?.id) return null
  const take = takeOf(store, view)
  return {
    at: { box: view.asset.id, ...(take.id && { take: take.id }) },
    words: [view.localName, take.words].filter(Boolean).join(", "),
    icon: KIND_ICONS[view.asset.kind],
  }
}

/** The box in Focus and its take on screen; on the canvas, what's selected there. */
export function lookedAt(store: CanvasStore, focused: string | null, selected: readonly string[]): LookedAt | null {
  if (focused || selected.length === 1) return boxAt(store, store.get(focused ?? selected[0]!))
  const ids = selected.flatMap((name) => store.get(name)?.asset?.id || [])
  return ids.length > 1 ? { at: { selected: ids }, words: `${ids.length} boxes` } : null
}

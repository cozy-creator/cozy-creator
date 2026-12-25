import type { CanvasStore } from "../CanvasStore"
import type { RawPin } from "./model"
import { hexOf } from "../shown"
import { landedOf } from "../state"
import { versionIn } from "../versions"

/** Resolve a fixed source against the originally chosen take and bytes. The
 * placement callback can arrive just before the server publishes its take ID. */
export function rawPin(store: CanvasStore, name: string, raw: string, expected?: RawPin | null): RawPin | undefined {
  const ref = store.mentionOf(raw.slice(1, -1), name)
  if (!ref?.number) return
  const node = store.get(ref.name)
  const version = versionIn(node?.asset, ref.number)
  const media = version?.main ?? (ref.number === 1 && !version ? landedOf(node) : undefined)
  if (media?.field !== "image" || version?.failure || version?.main?.absent) return
  const sha256 = "sha256:" + hexOf(media.sha256)
  if (expected && (sha256 !== expected.sha256 || (expected.takeId && expected.takeId !== version?.id))) return
  return version?.id ? { sha256, takeId: version.id } : { sha256 }
}

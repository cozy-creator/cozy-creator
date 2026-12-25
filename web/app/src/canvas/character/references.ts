import type { CanvasStore } from "../CanvasStore"
import { nameKey } from "../names"
import { baseOf } from "../ranges"
import type { FocusReferenceItem } from "../referenceColumn"
import { hexOf, selectedOf } from "../shown"
import { isRenderAsked, landedOf, placingOf } from "../state"
import { versionIn, versionOf } from "../versions"
import type { Character, RawPin } from "./model"

type RawStore = Pick<CanvasStore, "get" | "mentionOf">

function stripAngle(raw: string): string {
  return raw.startsWith("<") && raw.endsWith(">") ? raw.slice(1, -1) : raw
}

/** Canonical deduplication key for a Character raw mention (`<Node>` vs `<Node.N>`). */
export function rawMentionKey(raw: string): string {
  const inner = stripAngle(raw)
  const version = versionOf(baseOf(inner))
  return version ? `${nameKey(version.name)}.${version.number}` : nameKey(inner)
}

function pinnedMedia(node: ReturnType<RawStore["get"]>, number: number) {
  const version = versionIn(node?.asset, number)
  if (version) return { version, media: version.main }
  if (number !== 1) return { version: undefined, media: undefined }
  const landed = landedOf(node)
  if (landed) return { version: undefined, media: landed }
  const asset = node?.asset
  if (asset?.sha256 && asset.field && !asset.absent && !(asset.prefixes?.length)) {
    return { version: undefined, media: { sha256: asset.sha256, field: asset.field } }
  }
  return { version: undefined, media: undefined }
}

/** Resolve a fixed `<Node.N>` source against the chosen take and bytes. The
 * placement callback can arrive just before the server publishes its take ID. */
export function rawPin(store: RawStore, name: string, raw: string, expected?: RawPin | null): RawPin | undefined {
  const ref = store.mentionOf(stripAngle(raw), name)
  if (!ref?.number) return
  const node = store.get(ref.name)
  if (!node || nameKey(node.localName) === nameKey(name) || node.asset?.fields?.character) return
  const { version, media } = pinnedMedia(node, ref.number)
  if (media?.field !== "image" || version?.failure || version?.main?.absent) return
  const sha256 = "sha256:" + hexOf(media.sha256)
  if (expected && (sha256 !== expected.sha256 || (expected.takeId && expected.takeId !== version?.id))) return
  return version?.id ? { sha256, takeId: version.id } : { sha256 }
}

/** Unique target node names referenced by `character.raws`, for reactive UI subscriptions. */
export function rawTargetNames(store: RawStore, name: string, character: Character): string[] {
  const names = new Set<string>()
  for (const raw of character.raws) {
    const mention = stripAngle(raw)
    const said = store.mentionOf(mention, name)
    const target = said?.name ?? versionOf(baseOf(mention))?.name ?? mention
    if (target) names.add(target)
  }
  return [...names]
}

/**
 * Resolve Character `raws` for Focus mode's left References column.
 * - Unpinned `<Node>` dynamically follows `Node`'s currently selected take (`selectedOf(node)`),
 *   never falling back to a stale `rawPins` digest.
 * - Pinned `<Node.N>` resolves take `N`, falling back to a saved `rawPins[i]` digest only if
 *   the take or node was deleted.
 */
export function characterReferences(store: RawStore, name: string, character: Character): FocusReferenceItem[] {
  return character.raws.map((raw, i): FocusReferenceItem => {
    const pin = character.rawPins[i] ?? null
    const mention = stripAngle(raw)
    const said = store.mentionOf(mention, name)
    const parsedVersion = said
      ? said.number !== undefined
        ? { name: said.name, number: said.number }
        : null
      : versionOf(baseOf(mention))
    const targetName = said?.name ?? parsedVersion?.name ?? mention
    const node = said ? store.get(said.name) : undefined
    const isSelfOrChar = Boolean(node && (nameKey(node.localName) === nameKey(name) || node.asset?.fields?.character))

    if (!parsedVersion) {
      if (!said || !node || isSelfOrChar || (node.asset && node.asset.kind !== "image")) {
        return {
          key: `${i}:${raw}`, mention, displayName: mention, targetName,
          kind: "image", kindLabel: "Image", role: "reference",
          missing: true, making: false, clickable: false,
        }
      }
      const shown = selectedOf(node)
      const valid = Boolean(shown && shown.field === "image" && !shown.absent)
      const sha256 = valid && shown ? "sha256:" + hexOf(shown.sha256) : undefined
      const making = Boolean(!sha256 && node.asset && (node.asset.making?.length || node.ui.queued || isRenderAsked(node)))
      const aspect = valid && shown?.width && shown?.height ? shown.width / shown.height : undefined
      return {
        key: `${i}:${raw}`, mention, displayName: said.name, targetName,
        sha256, aspect, kind: "image", kindLabel: "Image", role: "reference",
        missing: false, making, clickable: Boolean(!placingOf(node)),
      }
    }

    const { version, media } = node && !isSelfOrChar
      ? pinnedMedia(node, parsedVersion.number)
      : { version: undefined, media: undefined }
    const liveValid = Boolean(media && media.field === "image" && !version?.failure && !version?.main?.absent)
    const liveSha = liveValid && media ? "sha256:" + hexOf(media.sha256) : undefined
    const sha256 = liveSha ?? pin?.sha256
    const aspect = liveValid && version?.main?.width && version?.main?.height
      ? version.main.width / version.main.height
      : undefined
    return {
      key: `${i}:${raw}`,
      mention,
      displayName: said ? `${said.name}.${parsedVersion.number}` : mention,
      targetName,
      version: parsedVersion.number,
      sha256,
      aspect,
      kind: "image",
      kindLabel: "Image",
      role: "reference",
      missing: !sha256,
      making: false,
      clickable: Boolean(liveSha && node && !placingOf(node)),
    }
  })
}

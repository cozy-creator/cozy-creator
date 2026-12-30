import type { Asset } from "../api/calcifer"
import { nameKey } from "./names"
import { baseOf, splitRolePrefix } from "./ranges"
import { type Shown } from "./shown"
import { numbersOf, SELF, versionIn, versionOf } from "./versions"

export interface MediaPickerCandidate {
  mention: string
  label: string
  sha256?: string
  isSelf?: boolean
}

export interface AnchoredMenuPlacement {
  left: number
  top?: number
  bottom?: number
  maxHeight: number
  flipped: boolean
}

const MEDIA_KINDS = new Set(["image", "video", "audio"])

/** Computes viewport-clamped `position: fixed` placement for a portaled picker menu anchored to a trigger button,
 *  flipping cleanly above the trigger when space below is tight. */
export function computeAnchoredMenuPlacement(
  anchor: { left: number; right: number; top: number; bottom: number },
  viewport: { width: number; height: number },
  menuWidth = 280,
  preferredMaxHeight = 320,
  gap = 6,
  margin = 12,
): AnchoredMenuPlacement {
  const width = Math.min(menuWidth, Math.max(180, viewport.width - margin * 2))
  const maxLeft = Math.max(margin, viewport.width - margin - width)
  const left = Math.round(Math.min(maxLeft, Math.max(margin, anchor.right - width)))
  const spaceBelow = Math.max(0, viewport.height - anchor.bottom - gap - margin)
  const spaceAbove = Math.max(0, anchor.top - gap - margin)
  const flipThreshold = Math.min(preferredMaxHeight, 180)

  if (spaceBelow < flipThreshold && spaceAbove > spaceBelow) {
    const bottom = Math.round(Math.max(margin, viewport.height - anchor.top + gap))
    const maxHeight = Math.round(Math.max(120, Math.min(preferredMaxHeight, viewport.height - bottom - margin)))
    return { left, bottom, maxHeight, flipped: true }
  }

  const top = Math.round(Math.max(margin, anchor.bottom + gap))
  const maxHeight = Math.round(Math.max(120, Math.min(preferredMaxHeight, viewport.height - top - margin)))
  return { left, top, maxHeight, flipped: false }
}

/** Canonical box key for a media reference mention (`"person_1.2"` and `"Person_1"` both resolve to `"person_1"`). */
export function mediaRefKey(mention: string): string {
  const base = baseOf(mention)
  return nameKey(versionOf(base)?.name ?? base)
}

/** Lists pickable project media assets matching `accept` (e.g. `"image"`), optionally including the card's own latest version (`self.N`). */
export function projectMediaCandidates({
  names,
  kindOf,
  fileOf,
  accept,
  selfAsset,
  includeSelfVersion = false,
}: {
  names: readonly string[]
  kindOf: (mention: string) => string | undefined
  fileOf: (mention: string) => Shown | null
  accept?: string | null
  selfAsset?: Asset
  includeSelfVersion?: boolean
}): MediaPickerCandidate[] {
  const want = accept && accept !== "file" ? accept : null
  const matchesKind = (kind: string | undefined) => Boolean(kind && (want ? kind === want : MEDIA_KINDS.has(kind)))
  const out: MediaPickerCandidate[] = []
  const seen = new Set<string>()

  if (includeSelfVersion && selfAsset && matchesKind(selfAsset.kind)) {
    const latest = numbersOf(selfAsset).at(-1)
    if (latest !== undefined) {
      const version = versionIn(selfAsset, latest)?.main
      const imageSha =
        version && !version.absent && version.field === "image"
          ? version.sha256
          : !selfAsset.absent && selfAsset.kind === "image"
            ? selfAsset.sha256
            : undefined
      const mention = `${SELF}.${latest}`
      seen.add(nameKey(mention))
      out.push({
        mention,
        label: `This ${selfAsset.kind} (v${latest})`,
        sha256: imageSha || undefined,
        isSelf: true,
      })
    }
  }

  for (const raw of names) {
    if (!raw || raw.includes(":")) continue
    if (splitRolePrefix(raw).role.kind !== "reference") continue
    const key = nameKey(raw)
    if (seen.has(key)) continue
    const kind = kindOf(raw)
    if (!matchesKind(kind)) continue
    seen.add(key)
    const file = fileOf(raw)
    out.push({
      mention: raw,
      label: raw,
      sha256: file && !file.absent && (file.field === "image" || file.field === "video") ? file.sha256 : undefined,
    })
  }

  return out
}

import type { Asset, Tool, ToolField } from "../api/calcifer"
import { isAutoTool } from "./autoRoute"
import { newRow } from "./controls"
import { effectivePromptText, getEnhancedEntry, hasActiveEnhanced, withEnhancedEntry } from "./enhancedPrompts"
import { nameKey } from "./names"
import { operationOf } from "./palette"
import { baseOf, splitRolePrefix } from "./ranges"
import { enhancedModelKey } from "./rewrite"
import { madeHere, type Shown } from "./shown"
import { placingOf, type NodeOverlay, type NodeUiState } from "./state"
import { mentionsIn, rowsIn, withMentions } from "./text"
import { numbersOf, SELF, versionIn, versionOf } from "./versions"

/** Feature flag gating Face Identity UI (`Face: Off / Refine / Lock`, `face-identity/*` palette tools,
 *  and `face_*` override slots) until face weights are published & GPU-verified on TensorHub. */
export const FACE_IDENTITY_UI_ENABLED = false

/** Universal wire field name for post-generation face-identity preservation on image/video generation tools. */
export const FACE_IDENTITY_FIELD = "face_identity"

export const FACE_IDENTITY_MODES = ["off", "refine", "lock"] as const
export type FaceIdentityMode = (typeof FACE_IDENTITY_MODES)[number]

export type FocusFaceIdentityView = {
  ui: Pick<NodeUiState, "here" | "hereWords">
  overlay: NodeOverlay
}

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

export const FACE_IDENTITY_OFF_TOOLTIP = "Off: standard generation without face post-pass"
export const FACE_IDENTITY_REFINE_TOOLTIP = "Refine: zoomed face detailer (natural lighting)"
export const FACE_IDENTITY_LOCK_TOOLTIP = "Lock: post-gen face swap for strict likeness"

export const FACE_IDENTITY_LABELS: Record<FaceIdentityMode, string> = {
  off: "Off",
  refine: "Refine",
  lock: "Lock",
}

export const FACE_IDENTITY_TOOLTIPS: Record<FaceIdentityMode, string> = {
  off: FACE_IDENTITY_OFF_TOOLTIP,
  refine: FACE_IDENTITY_REFINE_TOOLTIP,
  lock: FACE_IDENTITY_LOCK_TOOLTIP,
}

const STANDALONE_FACE_PACKAGE = /^(?:_\/)?face-identity(?:\/|$)/i
const STANDALONE_FACE_FUNCTION = /(?:^|\/)(?:refine_faces|swap_face)$/i
const EXCLUDED_PACKAGES = /(?:^|\/)(?:face-identity|birefnet|upscale-models|relayvsr|orbit|hy-nomas|kandinsky-6)$/i
const EXCLUDED_FUNCTIONS = /(?:^|\/)(?:refine_faces|swap_face|remove_background|upscale(?:_image)?|super[_-]?resolution)$/i
const NEGATIVE_FIELD = /^neg(ative)?(_|$)/i
const MEDIA_KINDS = new Set(["image", "video", "audio"])

/** Normalizes any stored `face_identity` value into `"off" | "refine" | "lock"`. */
export function parseFaceIdentity(value: unknown): FaceIdentityMode {
  if (typeof value !== "string") return "off"
  const normalized = value.trim().toLowerCase()
  if (normalized === "refine") return "refine"
  if (normalized === "lock") return "lock"
  return "off"
}

/** Converts a UI mode selection into the persisted wire value (`null` clears back to default `"off"`). */
export function faceIdentityWriteValue(mode: FaceIdentityMode): "refine" | "lock" | null {
  return mode === "off" ? null : mode
}

/** Whether face matching is active (`"refine"` or `"lock"`). */
export function isMatchFacesOn(mode: FaceIdentityMode): boolean {
  return mode === "refine" || mode === "lock"
}

/** Whether strict post-generation face swap lock is active (`"lock"`). */
export function isStrongLockOn(mode: FaceIdentityMode): boolean {
  return mode === "lock"
}

/** Next stored value when toggling `Match faces` (`"refine"` when turning on, `null` to clear back to default off). */
export function toggleMatchFaces(current: unknown): "refine" | null {
  return isMatchFacesOn(parseFaceIdentity(current)) ? null : "refine"
}

/** Next stored value when toggling `Strong lock` (`"refine"` <-> `"lock"`). */
export function toggleStrongLock(current: unknown): "refine" | "lock" {
  return isStrongLockOn(parseFaceIdentity(current)) ? "refine" : "lock"
}

/** Whether `tool` (or a tool ID string) is one of the standalone face-identity post-processing tools (`refine_faces` / `swap_face`). */
export function isFaceIdentityTool(tool: Tool | string | undefined | null): boolean {
  if (!tool) return false
  if (typeof tool === "string") return STANDALONE_FACE_PACKAGE.test(tool) || STANDALONE_FACE_FUNCTION.test(tool)
  return (
    STANDALONE_FACE_PACKAGE.test(tool.package) ||
    STANDALONE_FACE_PACKAGE.test(tool.id) ||
    STANDALONE_FACE_FUNCTION.test(tool.id) ||
    STANDALONE_FACE_FUNCTION.test(tool.function)
  )
}

function acceptsImagePrompt(field: ToolField): boolean {
  return !NEGATIVE_FIELD.test(field.field) && field.type === "prompt" && (!field.takes || field.takes.includes("image"))
}

function hasImagePromptField(fields: readonly ToolField[]): boolean {
  return fields.some(
    (field) => acceptsImagePrompt(field) || (field.type === "group" && Boolean(field.members?.length) && hasImagePromptField(field.members ?? [])),
  )
}

/** Whether `tool` is an image or video generation tool that supports universal `face_identity` (`"off" | "refine" | "lock"`).
 *  Excludes upscalers, background removal (`birefnet`), standalone face-identity post-processors (`refine_faces`, `swap_face`),
 *  timeline/text/audio tools, and video models without prompt-image reference support. */
export function supportsFaceIdentity(tool: Tool | undefined): boolean {
  if (!tool) return false
  if (isAutoTool(tool.id)) return tool.makes === "image" || tool.makes === "video"
  if ((tool.makes !== "image" && tool.makes !== "video") || madeHere(tool.id)) return false
  const op = operationOf(tool)
  if (op !== "image" && op !== "video") return false
  if (EXCLUDED_PACKAGES.test(tool.package) || EXCLUDED_FUNCTIONS.test(tool.id) || EXCLUDED_FUNCTIONS.test(tool.function)) {
    return false
  }
  return tool.fields.some((field) => field.field === FACE_IDENTITY_FIELD) || hasImagePromptField(tool.fields)
}

/** Finds the primary image-accepting prompt field where the Focus reference face picker inserts/removes `<name>` mentions. */
export function primaryImagePromptTarget(fields: readonly ToolField[]): { field: string; member?: string } | null {
  const top = fields.find((field) => !NEGATIVE_FIELD.test(field.field) && acceptsImagePrompt(field))
  if (top) return { field: top.field }
  for (const field of fields) {
    if (field.type !== "group" || !field.list || !field.members?.length) continue
    const member = field.members.find((item) => !NEGATIVE_FIELD.test(item.field) && acceptsImagePrompt(item))
    if (member) return { field: field.field, member: member.field }
  }
  return null
}

/** Extracts plain `<name>` mentions (excluding `<edit:...>` and `<slot:...>`) from all image-accepting prompt fields. */
export function plainPromptMentions(fields: readonly ToolField[], values: Record<string, unknown>): string[] {
  const found: string[] = []
  const seen = new Set<string>()
  const collect = (list: readonly ToolField[], bag: Record<string, unknown>) => {
    for (const field of list) {
      const value = bag[field.field]
      if (acceptsImagePrompt(field)) {
        if (typeof value !== "string") continue
        for (const mention of mentionsIn(value)) {
          if (splitRolePrefix(mention).role.kind !== "reference") continue
          if (seen.has(mention)) continue
          seen.add(mention)
          found.push(mention)
        }
      } else if (field.type === "group" && field.members?.length) {
        if (field.list) {
          for (const row of rowsIn(value)) collect(field.members, row)
        } else if (value && typeof value === "object" && !Array.isArray(value)) {
          collect(field.members, value as Record<string, unknown>)
        }
      }
    }
  }
  collect(fields, values)
  return found
}

/** Canonical box key for a face reference mention (`"person_1.2"` and `"Person_1"` both resolve to `"person_1"`). */
export function faceRefKey(mention: string): string {
  const base = baseOf(mention)
  return nameKey(versionOf(base)?.name ?? base)
}

/** Returns deduplicated plain `<name>` image mentions currently active across the card's image-accepting prompt fields. */
export function activeFaceReferences(
  fields: readonly ToolField[],
  values: Record<string, unknown>,
  resolveKind: (mention: string) => string | undefined,
): string[] {
  const active: string[] = []
  const seen = new Set<string>()
  for (const mention of plainPromptMentions(fields, values)) {
    if (resolveKind(mention) !== "image") continue
    const key = faceRefKey(mention)
    if (seen.has(key)) continue
    seen.add(key)
    active.push(mention)
  }
  return active
}

/** Whether plain `<refName>` (ignoring `<edit:refName>` and `<slot:...>`) already appears in `text`. */
export function hasPlainFaceRefInText(text: string, refName: string): boolean {
  const targetKey = faceRefKey(refName)
  return withMentions(text).some((part) => {
    if (!part.mention) return false
    const inner = part.text.slice(1, -1)
    return splitRolePrefix(inner).role.kind === "reference" && faceRefKey(inner) === targetKey
  })
}

/** Returns `values` overlaid with the active `enhanced[modelKey].prompt` on the primary prompt field,
 *  carrying forward any mentions from Original not spelled with `<...>` in Enhanced
 *  (matching `crates/calcifer/src/project/binder.rs` effective-prompt resolution). */
export function effectiveFaceValues(
  fields: readonly ToolField[],
  values: Record<string, unknown>,
  toolId?: string | null,
): Record<string, unknown> {
  const modelKey = enhancedModelKey(toolId, values.models) ?? ""
  if (!modelKey) return values
  const entry = getEnhancedEntry(values.enhanced, modelKey)
  if (!hasActiveEnhanced(entry)) return values
  const primary = primaryImagePromptTarget(fields)
  if (!primary || primary.member) return values
  const original = typeof values[primary.field] === "string" ? (values[primary.field] as string) : ""
  const effective = effectivePromptText(original, values.enhanced, modelKey)
  const effectiveKeys = new Set(mentionsIn(effective).map(faceRefKey))
  const carried = mentionsIn(original).filter((m) => !effectiveKeys.has(faceRefKey(m)))
  const combined = carried.length > 0 ? `${carried.map((m) => `<${m}>`).join(" ")} ${effective}`.trim() : effective
  return { ...values, [primary.field]: combined }
}

/** Recursively removes plain `<mention>` across all non-negative image-accepting prompt fields (top-level, non-list groups, and list groups). */
function removeFaceRefAcrossFields(
  fields: readonly ToolField[],
  bag: Record<string, unknown>,
  mention: string,
): Record<string, unknown> {
  const patch: Record<string, unknown> = {}
  for (const field of fields) {
    if (acceptsImagePrompt(field)) {
      const current = bag[field.field]
      if (typeof current !== "string") continue
      const { next, added } = toggleFaceReferenceInText(current, mention)
      if (!added) patch[field.field] = next
    } else if (field.type === "group" && field.members?.length) {
      const current = bag[field.field]
      if (field.list) {
        const rows = rowsIn(current)
        let changed = false
        const nextRows = rows.map((row) => {
          const rowPatch = removeFaceRefAcrossFields(field.members ?? [], row, mention)
          if (Object.keys(rowPatch).length > 0) {
            changed = true
            return { ...row, ...rowPatch }
          }
          return row
        })
        if (changed) patch[field.field] = nextRows
      } else if (current && typeof current === "object" && !Array.isArray(current)) {
        const nested = current as Record<string, unknown>
        const nestedPatch = removeFaceRefAcrossFields(field.members, nested, mention)
        if (Object.keys(nestedPatch).length > 0) {
          patch[field.field] = { ...nested, ...nestedPatch }
        }
      }
    }
  }
  return patch
}

/** Builds an atomic `store.setFields` patch for toggling a reference face `<mention>` from the Focus picker.
 *  - When `enhanced[modelKey].prompt` is active, keeps `enhanced[modelKey].prompt` synced so `binder.rs` binds
 *    the reference and forwards `face_identity` on Render (and keeps Original synced cleanly).
 *  - When removing (`isSelected === true`), removes `<mention>` across ALL non-negative image-accepting prompt
 *    fields (top-level, non-list groups, and list groups).
 *  - When inserting into an empty list-group (e.g. `beats`), seeds row defaults with `newRow(group)`. */
export function buildFaceRefTogglePatch({
  fields,
  values,
  toolId,
  mention,
  isSelected,
}: {
  fields: readonly ToolField[]
  values: Record<string, unknown>
  toolId?: string | null
  mention: string
  isSelected: boolean
}): Record<string, unknown> {
  const modelKey = enhancedModelKey(toolId, values.models) ?? ""
  const enhancedEntry = modelKey ? getEnhancedEntry(values.enhanced, modelKey) : undefined
  const enhancedActive = hasActiveEnhanced(enhancedEntry)
  const promptTarget = primaryImagePromptTarget(fields)
  const patch: Record<string, unknown> = {}

  if (isSelected) {
    Object.assign(patch, removeFaceRefAcrossFields(fields, values, mention))
    if (enhancedActive && promptTarget && !promptTarget.member) {
      const currentEnhanced = enhancedEntry?.prompt ?? ""
      const { next, added } = toggleFaceReferenceInText(currentEnhanced, mention)
      if (!added) {
        patch.enhanced = withEnhancedEntry(values.enhanced, modelKey, { prompt: next })
      }
    }
    return patch
  }

  if (!promptTarget) return patch

  if (!promptTarget.member) {
    const currentOriginal = typeof values[promptTarget.field] === "string" ? (values[promptTarget.field] as string) : ""
    if (!hasPlainFaceRefInText(currentOriginal, mention)) {
      patch[promptTarget.field] = toggleFaceReferenceInText(currentOriginal, mention).next
    }
    if (enhancedActive) {
      const currentEnhanced = enhancedEntry?.prompt ?? ""
      if (!hasPlainFaceRefInText(currentEnhanced, mention)) {
        const nextEnhanced = toggleFaceReferenceInText(currentEnhanced, mention).next
        patch.enhanced = withEnhancedEntry(values.enhanced, modelKey, { prompt: nextEnhanced })
      }
    }
    return patch
  }

  const group = fields.find((field) => field.field === promptTarget.field)
  const rows = rowsIn(values[promptTarget.field])
  const firstRow = rows[0] ?? (group ? newRow(group) : {})
  const current = typeof firstRow[promptTarget.member] === "string" ? (firstRow[promptTarget.member] as string) : ""
  const { next } = toggleFaceReferenceInText(current, mention)
  patch[promptTarget.field] = rows.length
    ? [{ ...firstRow, [promptTarget.member]: next }, ...rows.slice(1)]
    : [{ ...firstRow, [promptTarget.member]: next }]
  return patch
}

/** Toggles a plain `<refName>` reference mention in prompt `text` without touching `<edit:refName>` or other mentions. */
export function toggleFaceReferenceInText(text: string, refName: string): { next: string; added: boolean } {
  const targetKey = faceRefKey(refName)
  const parts = withMentions(text)
  let removed = false
  const kept: string[] = []
  for (const part of parts) {
    if (part.mention) {
      const inner = part.text.slice(1, -1)
      if (splitRolePrefix(inner).role.kind === "reference" && faceRefKey(inner) === targetKey) {
        removed = true
        continue
      }
    }
    kept.push(part.text)
  }
  if (removed) {
    const cleaned = kept
      .join("")
      .replace(/[ \t]{2,}/g, " ")
      .replace(/^[ \t]+|[ \t]+$/gm, "")
      .trim()
    return { next: cleaned, added: false }
  }
  const trimmed = text.trimEnd()
  const next = trimmed ? `${trimmed} <${refName}>` : `<${refName}>`
  return { next, added: true }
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
      sha256: file && !file.absent && file.field === "image" ? file.sha256 : undefined,
    })
  }

  return out
}

function hasBoundImageReferenceObject(fields: readonly ToolField[], values: Record<string, unknown>): boolean {
  for (const field of fields) {
    const value = values[field.field]
    if (acceptsImagePrompt(field)) {
      if (value && typeof value === "object" && !Array.isArray(value)) {
        const references = (value as { references?: unknown }).references
        if (
          Array.isArray(references) &&
          references.some((ref) => ref && typeof ref === "object" && (ref as { type?: unknown }).type === "image")
        ) {
          return true
        }
      }
    } else if (field.type === "group" && field.members?.length) {
      if (field.list) {
        if (rowsIn(value).some((row) => hasBoundImageReferenceObject(field.members ?? [], row))) return true
      } else if (value && typeof value === "object" && !Array.isArray(value)) {
        if (hasBoundImageReferenceObject(field.members, value as Record<string, unknown>)) return true
      }
    }
  }
  return false
}

/** Whether the card's image-accepting prompt fields contain at least one plain `<name>` image reference
 *  (ignoring `<edit:name>` targets, `<slot:name>` mentions, and non-image assets like text/video/audio). */
export function hasPlainImageReference(
  fields: readonly ToolField[],
  values: Record<string, unknown>,
  resolveKind: (mention: string) => string | undefined,
): boolean {
  if (plainPromptMentions(fields, values).some((mention) => resolveKind(mention) === "image")) return true
  return hasBoundImageReferenceObject(fields, values)
}

/** Whether the Focus `Face: Off / Refine / Lock` control should render in the model bar for a card.
 *  Visible while composing in Focus on a supported image/video generation tool when at least one plain `<name>` image
 *  reference is present, a non-`"off"` `face_identity` setting is already saved, OR pickable project image assets exist
 *  so the user can select `Refine`/`Lock` and pick a reference face image directly. */
export function shouldShowFaceIdentity({
  view,
  tool,
  fields,
  values,
  resolveKind,
  hasImageCandidates = false,
}: {
  view: FocusFaceIdentityView
  tool: Tool | undefined
  fields?: readonly ToolField[]
  values: Record<string, unknown>
  resolveKind: (mention: string) => string | undefined
  hasImageCandidates?: boolean
}): boolean {
  if (!view.ui.here || !view.ui.hereWords || placingOf(view as never)) return false
  if (!supportsFaceIdentity(tool)) return false
  if (isMatchFacesOn(parseFaceIdentity(values[FACE_IDENTITY_FIELD]))) return true
  if (hasImageCandidates) return true
  const declared = fields ?? tool?.fields ?? []
  return hasPlainImageReference(declared, values, resolveKind)
}

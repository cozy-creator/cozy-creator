import type { Tool } from "../api/calcifer"
import { autoToolForKind, isAutoTool } from "./autoRoute"
import { isRenderAsked, placingOf, type CanvasStore, type NodeRecord } from "./CanvasStore"
import { fieldsOf, mainText } from "./controls"
import { type CropRect, framePixelAspect } from "./cropMath"
import { nameKey } from "./names"
import { angleOf, degrees, FPS, framesIn, isEditMention, mentionRoleOf, rangeOf, stripRolePrefix, timecode } from "./ranges"
import { shapeNear } from "./controls"
import { SELF } from "./versions"
import { mentionsIn, slotDisplayLabel, textsIn } from "./text"

export type ReferenceMediaKind = "image" | "video" | "audio" | "text" | "file"

export interface FocusReferenceItem {
  key: string
  mention: string
  targetName: string
  displayName: string
  version?: number
  kind: ReferenceMediaKind
  role: "reference" | "slot"
  roleLabel?: string
  kindLabel: string
  sha256?: string
  aspect?: number
  snippet?: string
  making: boolean
  missing: boolean
  unused?: string
  clickable: boolean
}

const KIND_LABELS: Record<ReferenceMediaKind, string> = {
  image: "Image",
  video: "Video",
  audio: "Audio",
  text: "Text",
  file: "File",
}

function normalizeKind(raw: string | undefined): ReferenceMediaKind {
  if (raw === "image" || raw === "video" || raw === "audio" || raw === "text") return raw
  return "file"
}

function formatReferenceTitle(
  targetName: string,
  version: number | undefined,
  mention: string,
  fpsFallback: number,
  durationMs?: number | null,
): string {
  const base = version !== undefined ? `${targetName}.${version}` : targetName
  const angled = angleOf(mention)
  if (angled) return `${base} · ${degrees(angled)}`
  const range = rangeOf(mention)
  if (range) {
    const start = timecode(range.from, fpsFallback)
    const end = timecode(range.to ?? framesIn(durationMs, fpsFallback), fpsFallback)
    return `${base} · ${start}–${end}`
  }
  return base
}

function mentionDedupKey(
  mention: string,
  said: { name: string; number?: number } | null | undefined,
  slotFieldKeyOverride?: string,
): string {
  const parsedRole = mentionRoleOf(mention)
  const targetName = said?.name ?? stripRolePrefix(mention)
  const angled = angleOf(mention)
  const ranged = rangeOf(mention)
  const roleKey =
    parsedRole.kind === "edit"
      ? "edit"
      : parsedRole.kind === "slot"
        ? parsedRole.key === "ref"
          ? "ref"
          : `slot:${parsedRole.key}`
        : slotFieldKeyOverride
          ? `slot:${slotFieldKeyOverride}`
          : "ref"
  const spanTag = angled ? `a:${angled.from}-${angled.to ?? ""}` : ranged ? `r:${ranged.from}-${ranged.to ?? ""}` : ""
  return `${roleKey}:${nameKey(targetName)}:${said?.number ?? ""}:${spanTag}`
}

/**
 * Collects all non-edit reference assets (`<name>`, `<name.N>`, `<slot:name>`, `<ref:name>`)
 * referenced by `name`'s active prompt/slot fields in Focus mode.
 *
 * `<edit:...>` mentions are excluded so the edited target image exclusively owns the background
 * canvas while additional references appear simultaneously in the left references column.
 */
export function collectFocusReferences(
  store: CanvasStore,
  name: string,
  view: NodeRecord,
  tools: Map<string, Tool>,
): FocusReferenceItem[] {
  const asset = view.asset
  if (!asset?.tool) return []

  const fields = fieldsOf(asset, tools)
  const rawMentions: Array<{ mention: string; slotField?: (typeof fields)[number] }> = []
  for (const field of fields) {
    const val = store.valueOf(name, field.field)
    for (const text of textsIn(val)) {
      for (const mention of mentionsIn(text)) {
        rawMentions.push({ mention, slotField: field.type === "slot" ? field : undefined })
      }
    }
  }

  const toolFields = store.toolFieldsOf(name)
  const missingSet = new Set(asset.missing ?? [])
  const seen = new Set<string>()
  const items: FocusReferenceItem[] = []

  for (const { mention, slotField } of rawMentions) {
    const parsedRole = mentionRoleOf(mention)
    // Reserve the background canvas exclusively for `<edit:...>` targets; never list `<edit:...>` as a reference row.
    if (parsedRole.kind === "edit") continue

    const said = store.mentionOf(mention, name)
    const explicitMissing = missingSet.has(mention)
    if (!said && !explicitMissing) continue

    const isSlot = parsedRole.kind === "slot" || Boolean(slotField)
    const targetName = said?.name ?? stripRolePrefix(mention)
    const angled = angleOf(mention)
    const ranged = rangeOf(mention)
    const dedupKey = mentionDedupKey(mention, said, slotField?.field)
    if (seen.has(dedupKey)) continue
    seen.add(dedupKey)

    const targetView = said ? store.get(said.name) : undefined
    const file = said ? store.fileOf(mention, name) : null
    const kind = normalizeKind(store.kindOf(mention, name) ?? file?.field ?? targetView?.asset?.kind)
    const isMissing = Boolean(explicitMissing || said?.gone || (said && !targetView?.asset))
    const unused = isMissing ? undefined : asset.unused?.find((entry) => entry.mention === mention)?.why

    let roleLabel: string | undefined
    if (parsedRole.kind === "slot") {
      roleLabel = parsedRole.key === "ref" ? "Ref" : slotDisplayLabel(parsedRole.key, toolFields)
    } else if (slotField) {
      roleLabel = slotField.label
    } else if (angled) {
      roleLabel = degrees(angled)
    } else if (ranged) {
      roleLabel = "Clip"
    }

    let snippet: string | undefined
    if (kind === "text") {
      const textVal = targetView ? store.valueOf(targetView.localName, "text") : undefined
      const rawText = typeof textVal === "string" && textVal.trim() ? textVal.trim() : file?.text?.trim()
      if (rawText) snippet = rawText
    }

    const making = Boolean(
      !isMissing &&
        targetView?.asset &&
        !file &&
        (targetView.asset.making?.length || targetView.ui.queued || isRenderAsked(targetView)),
    )

    const aspect = file?.width && file?.height ? file.width / file.height : targetView?.ui.aspect
    const displayName = formatReferenceTitle(
      targetName,
      said?.number,
      mention,
      file?.fps ?? FPS,
      file?.duration_ms,
    )

    items.push({
      key: dedupKey,
      mention,
      targetName,
      displayName,
      version: said?.number,
      kind,
      role: isSlot ? "slot" : "reference",
      roleLabel,
      kindLabel: KIND_LABELS[kind],
      sha256: file && !file.absent ? file.sha256 : undefined,
      aspect,
      snippet,
      making,
      missing: isMissing,
      unused,
      clickable: Boolean(said && !isMissing && targetView?.asset && !placingOf(targetView) && nameKey(said.name) !== nameKey(name)),
    })
  }

  return items
}

/**
 * Ensures `<edit:self.${targetVersion}>` is present in `prompt` when initiating an outpaint
 * or non-destructive edit on an existing take of this node.
 * - Preserves any existing `<edit:...>` mention unchanged.
 * - Upgrades a bare non-edit `<self.N>` or `<nodeName.N>` mention to `<edit:self.${targetVersion}>`.
 * - Otherwise prepends `<edit:self.${targetVersion}> ` so Render runs an edit/outpaint instead of T2I.
 */
export function ensureEditTargetInPrompt(prompt: string, targetVersion: number, nodeName?: string): string {
  const safeVersion = Math.max(1, Math.floor(targetVersion))
  if (mentionsIn(prompt).some(isEditMention)) return prompt

  const editSelf = `<edit:${SELF}.${safeVersion}>`
  const escapedNode = nodeName ? nodeName.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") : null
  const selfRefPattern = escapedNode
    ? new RegExp(`<(?:${SELF}|${escapedNode})(?:\\.\\d+)?>`, "i")
    : new RegExp(`<${SELF}\\.\\d+>`, "i")
  if (selfRefPattern.test(prompt)) {
    return prompt.replace(selfRefPattern, editSelf)
  }

  const trimmed = prompt.trimStart()
  if (!trimmed) return `${editSelf} `
  return `${editSelf} ${trimmed}`
}

export interface ApplyEditFramePatchInput {
  name: string
  view: NodeRecord
  tools: Map<string, Tool>
  frame: CropRect
  srcW: number
  srcH: number
  targetVersion?: number
  currentValues: Record<string, unknown>
}

/** Save crop geometry and its target together. Only Original fields can specify the edit target. */
export function buildApplyEditFramePatch({
  name,
  view,
  tools,
  frame,
  srcW,
  srcH,
  targetVersion,
  currentValues,
}: ApplyEditFramePatchInput): Record<string, unknown> {
  const nextFields: Record<string, unknown> = {
    edit_frame: { x: frame.x, y: frame.y, w: frame.w, h: frame.h },
  }
  const asset = view.asset
  if (!asset) return nextFields

  const declared = fieldsOf(asset, tools)
  const shapeField = declared.find((held) => held.type === "shape")
  if (shapeField) {
    nextFields[shapeField.field] = shapeNear(shapeField, framePixelAspect(frame, srcW, srcH))
  }

  if (!asset.tool || targetVersion === undefined) return nextFields

  const tool = isAutoTool(asset.tool) ? autoToolForKind(asset.kind) : tools.get(asset.tool)
  const slotField = tool?.fields.find((field) => field.required && field.type === "slot" && field.accept === asset.kind)
  const primaryPrompt = mainText(declared)

  const allFieldMentions = declared.flatMap((field) => textsIn(currentValues[field.field])).flatMap(mentionsIn)
  const hasEditInFields = allFieldMentions.some(isEditMention)
  if (slotField && !primaryPrompt) {
    const slotVal = typeof currentValues[slotField.field] === "string" ? (currentValues[slotField.field] as string) : ""
    if (!slotVal.trim()) {
      nextFields[slotField.field] = `<${SELF}.${Math.max(1, Math.floor(targetVersion))}>`
    }
    return nextFields
  }

  if (primaryPrompt && !hasEditInFields) {
    const original = typeof currentValues[primaryPrompt.field] === "string" ? (currentValues[primaryPrompt.field] as string) : ""
    nextFields[primaryPrompt.field] = ensureEditTargetInPrompt(original, targetVersion, name)
  }

  return nextFields
}

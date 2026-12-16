import type { Tool } from "../api/calcifer"
import { autoToolForKind, isAutoTool } from "./autoRoute"
import { isRenderAsked, placingOf, type CanvasStore, type NodeRecord } from "./CanvasStore"
import { fieldsOf, mainText } from "./controls"
import { type CropRect, framePixelAspect } from "./cropMath"
import { effectivePromptText, getEnhancedEntry, hasActiveEnhanced, withEnhancedEntry } from "./enhancedPrompts"
import { nameKey } from "./names"
import { angleOf, degrees, FPS, framesIn, isEditMention, mentionRoleOf, rangeOf, stripRolePrefix, timecode } from "./ranges"
import { enhancedModelKey } from "./rewrite"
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

export interface PromptMentionResolver {
  mentionOf(mention: string): { name: string; number?: number; gone?: boolean } | null
  kindOf(mention: string): string | undefined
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
 * Resolves mentions on the primary prompt field matching #4612 (`binder.rs:overridden_original_prompt` +
 * `prompt_with_carried`):
 * - Keeps active Enhanced mentions first when Enhanced overrides Original.
 * - Carries forward Original media, `<slot:...>`, and `<edit:...>` mentions not already covered by
 *   canonical target key in Enhanced (carrying Original's `<edit:...>` when Enhanced omits angle brackets).
 * - Skips carried-only `text` boxes (already folded into Enhanced during rewrite).
 */
export function collectPrimaryPromptMentions(
  original: string,
  enhancedRaw: unknown,
  modelKey: string,
  resolve: PromptMentionResolver,
): string[] {
  const effective = effectivePromptText(original, enhancedRaw, modelKey)
  const enhancedMentions = mentionsIn(effective)
  if (effective === original) return enhancedMentions

  const covered = new Set<string>()
  const out: string[] = []
  let hasEnhancedEdit = false

  for (const mention of enhancedMentions) {
    if (isEditMention(mention)) hasEnhancedEdit = true
    const key = mentionDedupKey(mention, resolve.mentionOf(mention))
    covered.add(key)
    out.push(mention)
  }

  for (const mention of mentionsIn(original)) {
    if (resolve.kindOf(mention) === "text") continue
    if (isEditMention(mention) && hasEnhancedEdit) continue
    const key = mentionDedupKey(mention, resolve.mentionOf(mention))
    if (covered.has(key)) continue
    covered.add(key)
    out.push(mention)
  }

  return out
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
  const primary = mainText(fields)
  const modelKey = enhancedModelKey(asset.tool, store.valueOf(name, "models")) ?? ""
  const enhancedRaw = store.valueOf(name, "enhanced")
  const resolver: PromptMentionResolver = {
    mentionOf: (mention) => store.mentionOf(mention, name),
    kindOf: (mention) => store.kindOf(mention, name),
  }

  const rawMentions: Array<{ mention: string; slotField?: (typeof fields)[number] }> = []
  for (const field of fields) {
    const val = store.valueOf(name, field.field)
    if (primary && field.field === primary.field) {
      const original = typeof val === "string" ? val : ""
      for (const mention of collectPrimaryPromptMentions(original, enhancedRaw, modelKey, resolver)) {
        rawMentions.push({ mention })
      }
    } else {
      for (const text of textsIn(val)) {
        for (const mention of mentionsIn(text)) {
          rawMentions.push({ mention, slotField: field.type === "slot" ? field : undefined })
        }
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

/** Whether `modelKey`'s rewrite profile natively preserves Cozy `<name>` / `<edit:name>` angle-bracket mentions
 *  (currently only `minimax-h3` video; image/positional models omit angle brackets and carry Original refs via binder.rs). */
export function modelUsesAngleMentions(modelKey: string | undefined): boolean {
  if (!modelKey) return false
  const pkg = modelKey.split("@")[0].split("/")[0].trim().toLowerCase()
  return pkg === "minimax-h3"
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

/**
 * Builds the atomic fields patch when saving an `edit_frame` onto a Focus card:
 * - Always writes `edit_frame: { x, y, w, h }` and matching `shape` (`aspect_ratio`) field.
 * - Checks BOTH `Original` fields and active `enhanced[modelKey].prompt` for any `<edit:...>` target
 *   so Original's carried `<edit:...>` is preserved without injecting a conflicting `<edit:self.N>` into Enhanced.
 * - When neither Original nor Enhanced has an `<edit:...>` and `targetVersion` is known (e.g. outpainting
 *   directly from an existing take), writes `<edit:self.${targetVersion}>` into Original (and into active Enhanced
 *   only for angle-mention models like `minimax-h3`; non-angle Enhanced prose stays clean as Original carries it).
 */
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

  // Check BOTH Original declared fields and active Enhanced prompt for an existing `<edit:...>` target.
  const allFieldMentions = declared.flatMap((field) => textsIn(currentValues[field.field])).flatMap(mentionsIn)
  const hasEditInFields = allFieldMentions.some(isEditMention)
  const modelKey = enhancedModelKey(asset.tool, currentValues.models)
  const enhancedEntry = modelKey ? getEnhancedEntry(currentValues.enhanced, modelKey) : undefined
  const activeEnhancedPrompt = modelKey && hasActiveEnhanced(enhancedEntry) ? (enhancedEntry?.prompt ?? "") : ""
  const hasEditInEnhanced = activeEnhancedPrompt ? mentionsIn(activeEnhancedPrompt).some(isEditMention) : false

  if (slotField && !primaryPrompt) {
    const slotVal = typeof currentValues[slotField.field] === "string" ? (currentValues[slotField.field] as string) : ""
    if (!slotVal.trim()) {
      nextFields[slotField.field] = `<${SELF}.${Math.max(1, Math.floor(targetVersion))}>`
    }
    return nextFields
  }

  if (primaryPrompt && !hasEditInFields && !hasEditInEnhanced) {
    const original = typeof currentValues[primaryPrompt.field] === "string" ? (currentValues[primaryPrompt.field] as string) : ""
    nextFields[primaryPrompt.field] = ensureEditTargetInPrompt(original, targetVersion, name)
    if (modelKey && activeEnhancedPrompt && enhancedEntry && modelUsesAngleMentions(modelKey)) {
      const updatedPrompt = ensureEditTargetInPrompt(activeEnhancedPrompt, targetVersion, name)
      nextFields.enhanced = withEnhancedEntry(currentValues.enhanced, modelKey, {
        ...enhancedEntry,
        prompt: updatedPrompt,
      })
    }
  }

  return nextFields
}

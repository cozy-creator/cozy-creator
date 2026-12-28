import { characterOf, resolveLook } from "./character/model"
import type { Tool } from "../api/calcifer"
import { activeEnhancedModelKey, type EnhancedEntry, lookupTool } from "./autoRoute"
import type { CanvasStore } from "./CanvasStore"
import { isRenderAsked, type NodeRecord } from "./state"
import { fieldsOf, mainText, shapeNear } from "./controls"
import { type CropRect, framePixelAspect, isOutpaintRect } from "./cropMath"
import { nameKey } from "./names"
import { PLATFORM_FIELDS } from "./platformFields"
import { angleOf, degrees, FPS, framesIn, isEditMention, mentionRoleOf, rangeOf, stripRolePrefix, timecode, type VideoFrameSource } from "./ranges"
import { SELF } from "./versions"
import { isEditPlate, mentionsIn, slotDisplayLabel, textsIn } from "./text"

export type ReferenceMediaKind = "image" | "video" | "audio" | "text" | "file"
export type ReferenceRole = "edit" | "reference" | "slot"

export interface FocusReferenceItem {
  key: string
  mention: string
  targetName: string
  displayName: string
  version?: number
  kind: ReferenceMediaKind
  role: ReferenceRole
  isEditTarget?: boolean
  roleLabel?: string
  kindLabel: string
  sha256?: string
  aspect?: number
  snippet?: string
  making: boolean
  missing: boolean
  unused?: string
  skippedLabel?: string
  clickable: boolean
}

/** Per-take provenance override used when viewing a landed (rendered or failed) take in Focus mode. */
export interface TakeReferencesOverride {
  /** True while the take's persisted snapshot is loading or unavailable (returns `[]` rather than stale draft refs). */
  pending?: boolean
  /** Take origin (`"imported"` always yields `[]`). */
  origin?: string | null
  /** Tool that generated this take (may differ from the node's current tool). */
  tool?: string | null
  /** Persisted authoring fields of this take (`take.fields`). */
  fields?: Record<string, unknown> | null
  /** Semantic reference IDs omitted by Qwen-4 for this take (`cl-1851`). */
  omittedReferences?: readonly string[] | null
  /** Include `<edit:...>` source targets in the left column (true when viewing a rendered/failed take). */
  includeEditTargets?: boolean
}

/**
 * Matches a Focus reference chip (`targetName` + optional character `look`) against Qwen-4's
 * `omitted_references` list (`cl-1851`), returning a concise chip badge label (`"Skipped"`,
 * `"Face skipped"`, or `"Body skipped"`).
 */
export function matchOmittedReferenceLabel(
  omittedReferences: readonly string[] | null | undefined,
  targetName: string,
  look?: string,
): string | undefined {
  if (!omittedReferences?.length) return undefined
  const omittedSet = new Set(
    omittedReferences
      .filter((id): id is string => typeof id === "string" && id.trim().length > 0)
      .map((id) => id.trim().toLowerCase()),
  )
  if (omittedSet.size === 0) return undefined
  const base = (look ? `${targetName}.${look}` : targetName).trim().toLowerCase()
  if (!base) return undefined
  if (omittedSet.has(base)) return "Skipped"
  const faceSkipped = omittedSet.has(`${base}.face`)
  const bodySkipped = omittedSet.has(`${base}.body`)
  if (faceSkipped && bodySkipped) return "Skipped"
  if (faceSkipped) return "Face skipped"
  if (bodySkipped) return "Body skipped"
  return undefined
}

function readDraftOmittedReferences(
  store: CanvasStore,
  name: string,
  asset: NonNullable<NodeRecord["asset"]>,
): string[] {
  const rewriter = String(store.valueOf(name, "rewriter") ?? "").trim().toLowerCase()
  if (/^(off|raw|none)$/.test(rewriter)) return []
  const rawEnhanced = store.valueOf(name, "enhanced")
  if (!rawEnhanced || typeof rawEnhanced !== "object" || Array.isArray(rawEnhanced)) return []
  const modelKey = activeEnhancedModelKey(asset.tool, store.valueOf(name, "models") ?? null)
  if (!modelKey) return []
  const enhancedMap = rawEnhanced as Record<string, EnhancedEntry>
  const stripPrefix = (k: string) => k.trim().replace(/^(_\/|local\/)/, "")
  const entry =
    enhancedMap[modelKey] ??
    Object.entries(enhancedMap).find(([k]) => stripPrefix(k) === modelKey)?.[1]
  if (!entry || entry.active !== true) return []
  const basis = asset.basis
  if (basis) {
    const plus = basis.indexOf("+")
    const legacyBasis = plus > 0 ? basis.slice(0, plus) : null
    if (!entry.basis || (entry.basis !== basis && entry.basis !== legacyBasis)) return []
  }
  return Array.isArray(entry.omitted_references)
    ? entry.omitted_references.filter((id): id is string => typeof id === "string" && id.trim().length > 0)
    : []
}

const NON_REFERENCE_TAKE_KEYS = new Set<string>([
  ...PLATFORM_FIELDS,
  "enhanced",
  "models",
  "lora",
  "loras",
  "seed",
  "rewriter",
  "aspect_ratio",
  "megapixels",
])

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
  source?: VideoFrameSource | null,
): string {
  const base = version !== undefined ? `${targetName}.${version}` : targetName
  const angled = angleOf(mention)
  if (angled) return `${base} · ${degrees(angled)}`
  const range = rangeOf(mention)
  if (range) {
    const start = timecode(range.from, fpsFallback)
    const end = timecode(range.to ?? framesIn(source, fpsFallback), fpsFallback)
    return `${base} · ${start}–${end}`
  }
  return base
}

function mentionDedupKey(
  mention: string,
  said: { name: string; number?: number; look?: string } | null | undefined,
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
  return `${roleKey}:${nameKey(targetName)}:${said?.number ?? said?.look ?? ""}:${spanTag}`
}

/**
 * Collects reference assets (`<name>`, `<name.N>`, `<slot:name>`, `<ref:name>`, and `<edit:...>` when
 * `takeOverride.includeEditTargets` is true) for Focus mode's left references column.
 *
 * - In draft mode (`takeOverride` omitted): reads the active draft's live fields via `store.valueOf`
 *   and excludes `<edit:...>` mentions (the edit target exclusively owns the draft center backdrop).
 * - In take-viewing mode (`takeOverride` provided): reads ONLY that take's persisted `fields` + `tool`
 *   and includes `<edit:...>` sources first with an `Edit` badge so the left rail always matches the
 *   viewed take rather than a different draft's stale references (cl-1411).
 */
export function collectFocusReferences(
  store: CanvasStore,
  name: string,
  view: NodeRecord,
  tools: Map<string, Tool>,
  takeOverride?: TakeReferencesOverride,
): FocusReferenceItem[] {
  const asset = view.asset
  if (!asset) return []

  const isTakeScoped = takeOverride !== undefined
  if (isTakeScoped) {
    if (takeOverride.pending || takeOverride.origin === "imported" || !takeOverride.fields) {
      return []
    }
  } else if (!asset.tool) {
    return []
  }

  const effectiveTool = isTakeScoped ? (takeOverride.tool ?? undefined) : asset.tool
  const fields = effectiveTool ? fieldsOf({ ...asset, tool: effectiveTool }, tools) : []
  const rawMentions: Array<{ mention: string; slotField?: (typeof fields)[number] }> = []

  if (isTakeScoped) {
    const takeFields = takeOverride.fields!
    const visitedKeys = new Set<string>()
    for (const field of fields) {
      visitedKeys.add(field.field)
      if (NON_REFERENCE_TAKE_KEYS.has(field.field)) continue
      const val = takeFields[field.field]
      for (const text of textsIn(val)) {
        for (const mention of mentionsIn(text)) {
          rawMentions.push({ mention, slotField: field.type === "slot" ? field : undefined })
        }
      }
    }
    for (const [key, val] of Object.entries(takeFields)) {
      if (visitedKeys.has(key) || NON_REFERENCE_TAKE_KEYS.has(key)) continue
      for (const text of textsIn(val)) {
        for (const mention of mentionsIn(text)) {
          rawMentions.push({ mention })
        }
      }
    }
  } else {
    for (const field of fields) {
      const val = store.valueOf(name, field.field)
      for (const text of textsIn(val)) {
        for (const mention of mentionsIn(text)) {
          rawMentions.push({ mention, slotField: field.type === "slot" ? field : undefined })
        }
      }
    }
  }

  const toolFields = isTakeScoped ? fields : store.toolFieldsOf(name)
  const missingSet = isTakeScoped ? new Set<string>() : new Set(asset.missing ?? [])
  const includeEditTargets = Boolean(takeOverride?.includeEditTargets)
  const omittedRefs = isTakeScoped
    ? (takeOverride.omittedReferences ?? [])
    : readDraftOmittedReferences(store, name, asset)
  const plate = toolFields.find(isEditPlate)
  const seen = new Set<string>()
  const editItems: FocusReferenceItem[] = []
  const otherItems: FocusReferenceItem[] = []

  for (const { mention, slotField } of rawMentions) {
    const parsedRole = mentionRoleOf(mention)
    const isPlate = plate && (slotField?.field === plate.field || (parsedRole.kind === "slot" && parsedRole.key === "plate")
      || (parsedRole.kind === "edit" && store.kindOf(mention, name) === "video"))
    const isEdit = parsedRole.kind === "edit" || isPlate
    // Image edits own the center backdrop. A video source stays visible in the references rail.
    if (isEdit && !isPlate && !includeEditTargets) continue

    const said = store.mentionOf(mention, name)
    const explicitMissing = missingSet.has(mention)
    if (!said && !explicitMissing && !isTakeScoped) continue

    const isSlot = !isEdit && (parsedRole.kind === "slot" || Boolean(slotField))
    const targetName = said?.name ?? stripRolePrefix(mention)
    const angled = angleOf(mention)
    const ranged = rangeOf(mention)
    const dedupKey = mentionDedupKey(isPlate ? `Edit:${stripRolePrefix(mention)}` : mention, said, slotField?.field)
    if (seen.has(dedupKey)) continue
    seen.add(dedupKey)

    const targetView = said ? store.get(said.name) : undefined
    const file = said ? store.fileOf(mention, name) : null
    const kind = normalizeKind(
      (said ? store.kindOf(mention, name) : undefined) ?? file?.field ?? targetView?.asset?.kind,
    )
    const isMissing = Boolean(!said || explicitMissing || said.gone || !targetView?.asset)
    const unused = isTakeScoped || isMissing ? undefined : asset.unused?.find((entry) => entry.mention === mention)?.why
    const skippedLabel =
      !isEdit && !isMissing && !unused
        ? matchOmittedReferenceLabel(omittedRefs, targetName, said?.look)
        : undefined

    let roleLabel: string | undefined
    if (isEdit) {
      roleLabel = "Edit"
    } else if (parsedRole.kind === "slot") {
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
      said?.look ? targetName + "." + said.look : targetName,
      said?.number,
      mention,
      file?.fps ?? FPS,
      file,
    )

    // A historic run must never borrow the Character’s current portrait for an earlier take.
    const character = characterOf(targetView?.asset?.fields?.character)
    const look = character && (said?.look ? resolveLook(character, said.look) : character.looks[0])
    const take = !isTakeScoped && !isMissing ? look?.takes.find((t) => t.id === look.approved) : undefined
    const item: FocusReferenceItem = {
      key: dedupKey,
      mention,
      targetName,
      displayName,
      version: said?.number,
      kind,
      role: isEdit ? "edit" : isSlot ? "slot" : "reference",
      ...(isEdit ? { isEditTarget: true } : {}),
      roleLabel,
      kindLabel: KIND_LABELS[kind],
      sha256: character ? take?.face : file && !file.absent ? file.sha256 : undefined,
      aspect,
      snippet,
      making,
      missing: isMissing,
      unused,
      ...(skippedLabel ? { skippedLabel } : {}),
      clickable: Boolean(said && !isMissing && targetView?.asset && nameKey(said.name) !== nameKey(name)),
    }
    if (isEdit) editItems.push(item)
    else otherItems.push(item)
  }

  return [...editItems, ...otherItems]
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
  /** Fallback `preserve_interior` default when `frame.preserve_interior` is omitted on an outpaint frame. */
  defaultPreserveInterior?: boolean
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
  defaultPreserveInterior,
}: ApplyEditFramePatchInput): Record<string, unknown> {
  const preserveInterior =
    isOutpaintRect(frame) && (frame.preserve_interior ?? defaultPreserveInterior ?? !view.ui.hereWords)
  const editFrame: CropRect = preserveInterior
    ? { x: frame.x, y: frame.y, w: frame.w, h: frame.h, preserve_interior: true }
    : { x: frame.x, y: frame.y, w: frame.w, h: frame.h }
  const nextFields: Record<string, unknown> = {
    edit_frame: editFrame,
  }
  const asset = view.asset
  if (!asset) return nextFields

  const declared = fieldsOf(asset, tools)
  const shapeField = declared.find((held) => held.type === "shape")
  if (shapeField) {
    nextFields[shapeField.field] = shapeNear(shapeField, framePixelAspect(frame, srcW, srcH))
  }

  if (!asset.tool || targetVersion === undefined) return nextFields

  const tool = lookupTool(tools, asset.tool, asset.kind)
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

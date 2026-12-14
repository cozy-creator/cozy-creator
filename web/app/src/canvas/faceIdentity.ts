import type { Tool, ToolField } from "../api/calcifer"
import { isAutoTool } from "./autoRoute"
import { operationOf } from "./palette"
import { splitRolePrefix } from "./ranges"
import { madeHere } from "./shown"
import { mentionsIn, rowsIn } from "./text"

/** Universal wire field name for post-generation face-identity preservation on image generation tools. */
export const FACE_IDENTITY_FIELD = "face_identity"

export type FaceIdentityMode = "off" | "refine" | "lock"

export type FocusFaceIdentityView = {
  here?: boolean
  hereWords?: boolean
  placing?: unknown
}

export const FACE_IDENTITY_REFINE_TOOLTIP = "Refine: zoomed face detailer (natural lighting)"
export const FACE_IDENTITY_LOCK_TOOLTIP = "Strong lock: post-gen face swap for strict likeness"

const EXCLUDED_PACKAGES = /(?:^|\/)(?:face-identity|birefnet|upscale-models)$/i
const EXCLUDED_FUNCTIONS = /(?:^|\/)(?:refine_faces|swap_face|remove_background|upscale(?:_image)?|super[_-]?resolution)$/i

/** Normalizes any stored `face_identity` value into `"off" | "refine" | "lock"`. */
export function parseFaceIdentity(value: unknown): FaceIdentityMode {
  if (typeof value !== "string") return "off"
  const normalized = value.trim().toLowerCase()
  if (normalized === "refine") return "refine"
  if (normalized === "lock") return "lock"
  return "off"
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

function acceptsImagePrompt(field: ToolField): boolean {
  return field.type === "prompt" && (!field.takes || field.takes.includes("image"))
}

function hasImagePromptField(fields: readonly ToolField[]): boolean {
  return fields.some(
    (field) => acceptsImagePrompt(field) || (field.type === "group" && Boolean(field.members?.length) && hasImagePromptField(field.members ?? [])),
  )
}

/** Whether `tool` is an image-generation tool that supports universal `face_identity` matching.
 *  Excludes non-image tools, upscalers, background removal (`birefnet`), and standalone face-identity post-processors (`refine_faces`, `swap_face`). */
export function supportsFaceIdentity(tool: Tool | undefined): boolean {
  if (!tool) return false
  if (isAutoTool(tool.id)) return tool.makes === "image"
  if (tool.makes !== "image" || madeHere(tool.id)) return false
  if (operationOf(tool) !== "image") return false
  if (EXCLUDED_PACKAGES.test(tool.package) || EXCLUDED_FUNCTIONS.test(tool.id) || EXCLUDED_FUNCTIONS.test(tool.function)) {
    return false
  }
  return tool.fields.some((field) => field.field === FACE_IDENTITY_FIELD) || hasImagePromptField(tool.fields)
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

/** Whether the `Match faces` control should render in the Focus model bar for a card.
 *  Visible only while composing in Focus on a supported image-generation tool when either at least one plain
 *  `<name>` image reference is present OR a non-`"off"` `face_identity` setting is already saved (so the user can turn it off cleanly). */
export function shouldShowFaceIdentity({
  view,
  tool,
  fields,
  values,
  resolveKind,
}: {
  view: FocusFaceIdentityView
  tool: Tool | undefined
  fields?: readonly ToolField[]
  values: Record<string, unknown>
  resolveKind: (mention: string) => string | undefined
}): boolean {
  if (!view.here || !view.hereWords || view.placing) return false
  if (!supportsFaceIdentity(tool)) return false
  if (isMatchFacesOn(parseFaceIdentity(values[FACE_IDENTITY_FIELD]))) return true
  const declared = fields ?? tool?.fields ?? []
  return hasPlainImageReference(declared, values, resolveKind)
}

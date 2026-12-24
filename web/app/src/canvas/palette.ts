import type { Asset, Tool, ToolField } from "../api/calcifer"
import { AUTO_TOOL, AUTO_TOOL_HINT, AUTO_TOOL_LABEL, autoToolForKind, isAutoEligibleKind, isAutoTool } from "./autoRoute"
import { CHARACTER_TOOL, EDIT, STORYBOARD_TOOL, TEXT_TOOL } from "./controls"
import { chatField } from "./chat"
import { madeHere, namesItsPackage } from "./shown"

// A picture, a video or a sound comes in as a file dropped, or a tool that makes it; words come in as Text. There's no list of blank
// boxes (Paul, 11-16: "if you want an image node, just drag an image on there, or drag an image tool on there").
export const OPERATIONS = [
  { key: "image", label: "Image", makes: "image" },
  { key: "upscale_image", label: "Upscale Image", makes: "image" },
  { key: "character", label: "Character", makes: "image" },
  { key: "video", label: "Video", makes: "video" },
  { key: "upscale_video", label: "Upscale Video", makes: "video" },
  { key: "storyboard", label: "Storyboard", makes: "image" },
  { key: "timeline", label: "Video Timeline", makes: "video" },
  { key: "chat", label: "Chat", makes: "text" },
  { key: "llm", label: "LLM", makes: "text" },
  { key: "text", label: "Text", makes: "text" },
] as const

/** The tools listed, the Video Timeline among them, with Text, which is the page's. */
export const withBuiltIns = (tools: Tool[]): Tool[] => [TEXT_TOOL, STORYBOARD_TOOL, CHARACTER_TOOL, ...tools.filter((tool) => tool.id !== STORYBOARD_TOOL.id && tool.id !== TEXT_TOOL.id && tool.id !== CHARACTER_TOOL.id)]

export type Operation = typeof OPERATIONS[number]["key"]
export interface PaletteEntry {
  key: Operation
  label: string
  makes: string
  tool?: Tool
  variants: Tool[]
  /** Each variant's row, by its id (`labelsOf`). */
  labels: Map<string, string>
}

const hasSource = (fields: ToolField[], kind: string): boolean => fields.some((field) =>
  (field.type === "slot" && field.required && field.accept === kind) ||
  (field.type === "group" && field.required && hasSource(field.members ?? [], kind)))

const nameOf = (tool: Tool) => `${tool.function} ${tool.label}`.toLowerCase()

/** A tool that changes what it's given, of the kind it makes: one it must be given, or its name says it edits. A video one is a row of
 *  Video called what it does (`modelLabel`). */
const changes = (tool: Tool) => /edit|inpaint|outpaint|vid2vid/.test(nameOf(tool)) || hasSource(tool.fields, tool.makes)

/** Operations describe the result. Image input on a VLM never makes it an image tool. What makes pictures is one group, whether or not it
 *  can edit one (Paul, 11-16: two groups of the same models was "confusing af"), and so is what makes video, a video edit its own row of it
 *  (Paul, 11-16: "eliminate the Edit Video section, and instead place it inside of 'Video' section"). */
export function operationOf(tool: Tool): Operation | null {
  if (tool.id === EDIT) return "timeline"
  if (tool.id === CHARACTER_TOOL.id) return "character"
  if (tool.id === STORYBOARD_TOOL.id) return "storyboard"
  if (tool.id === TEXT_TOOL.id) return "text"
  if (isAutoTool(tool.id)) return null
  if (madeHere(tool.id)) return null
  if (FACE_IDENTITY_TOOL.test(tool.package) || FACE_IDENTITY_TOOL.test(tool.id)) return null
  if (tool.makes === "text") return chatField(tool) ? "chat" : "llm"
  if (tool.makes !== "image" && tool.makes !== "video") return null
  if (/upscale|super.?resolution/.test(nameOf(tool))) return tool.makes === "image" ? "upscale_image" : "upscale_video"
  return tool.makes
}

const FACE_IDENTITY_TOOL = /^(?:_\/)?face-identity(?:\/|$)/i

/** A tool's row in its group: its model, its package's title as its description writes it (Calcifer's `title`: MiniMax H3, Qwen-Image-2.1),
 *  and for a video edit what it does too, its model said once: MiniMax H3 Edit beside MiniMax H3. */
export const modelLabel = (tool: Tool) => {
  if (tool.id === EDIT) return "Video Timeline"
  if (isAutoTool(tool.id)) return AUTO_TOOL_LABEL
  const title = tool.package_title || tool.label
  if (operationOf(tool) !== "video" || !changes(tool) || !tool.label || title.toLowerCase().endsWith(tool.label.toLowerCase())) return title
  return namesItsPackage(tool) ? tool.label : `${title} ${tool.label}`
}

/** Each row's words in its group, `modelLabel`'s; where two would read the same, each says its tool after its package's title: Qwen3 Caption
 *  beside Qwen3 Write (se-151), as a video edit says what it does. */
function labelsOf(tools: Tool[]): Map<string, string> {
  const plain = tools.map((tool) => [tool, modelLabel(tool)] as const)
  const count = new Map<string, number>()
  for (const [, label] of plain) count.set(label, (count.get(label) ?? 0) + 1)
  const said = (tool: Tool) => (namesItsPackage(tool) || !tool.package_title ? tool.label : `${tool.package_title} ${tool.label}`)
  return new Map(plain.map(([tool, label]) => [tool.id, (count.get(label) ?? 0) > 1 && tool.label ? said(tool) : label]))
}

/** Collators made once, when first sorted: `localeCompare` makes one a call (cl-1018: the palette's sort was 60 ms of a cold project open). */
let collators: { name: Intl.Collator; id: Intl.Collator } | null = null

/** A group's rows: what makes something new, then what changes what it's given (MiniMax H3, then MiniMax H3 Edit), each by name; local code
 *  last. Each tool's place is worked out once, not in every comparison. */
function inGroup(tools: Tool[]): { variants: Tool[]; labels: Map<string, string> } {
  const { name, id } = collators ??= { name: new Intl.Collator(undefined, { sensitivity: "base" }), id: new Intl.Collator() }
  const labels = labelsOf(tools)
  const keyed = tools.map((tool) => ({ tool, local: Number(Boolean(tool.local)), changes: Number(changes(tool)), label: labels.get(tool.id) ?? "" }))
  keyed.sort((a, b) => a.local - b.local || a.changes - b.changes || name.compare(a.label, b.label) || id.compare(a.tool.id, b.tool.id))
  return { variants: keyed.map(({ tool }) => tool), labels }
}

/** Stable operation rows; executable choices live in the node's model control. */
export function paletteEntries(tools: Tool[]): PaletteEntry[] {
  const available = withBuiltIns(tools)
  const operations = new Map(available.map((tool) => [tool, operationOf(tool)]))
  return OPERATIONS.map((operation) => {
    const { variants, labels } = inGroup(available.filter((tool) => operations.get(tool) === operation.key))
    return { ...operation, tool: variants[0], variants, labels }
  })
}

/** A tool attaches to the kind it produces. Timeline is a removable video tool; `cozy/auto` fits image, video, and audio nodes. */
export function toolFitsNode(tool: Tool, asset: Pick<Asset, "kind">): boolean {
  if (tool.id === STORYBOARD_TOOL.id || tool.id === TEXT_TOOL.id || tool.id === CHARACTER_TOOL.id) return false
  if (isAutoTool(tool.id)) return isAutoEligibleKind(asset.kind)
  if (FACE_IDENTITY_TOOL.test(tool.package) || FACE_IDENTITY_TOOL.test(tool.id)) return false
  return (!madeHere(tool.id) || tool.id === EDIT) && tool.makes === asset.kind
}

export interface ModelSwitcherOption {
  id: string
  label: string
  hint?: string
  isAuto: boolean
  tool: Tool
}

/**
 * Ordered choices for the Focus/node model selector dropdown:
 * - Exposes `"Auto"` (`cozy/auto`) as the top opt-in choice on generative image, video, and audio nodes
 *   (excluding Video Timeline editors and text/LLM nodes).
 * - Lists every fitting concrete tool for `asset.kind` underneath, sorted cleanly without duplicate `cozy/auto` rows.
 */
export function modelSwitcherOptions(
  asset: Pick<Asset, "kind" | "tool" | "timeline">,
  tools: Map<string, Tool> | Iterable<Tool>,
): ModelSwitcherOption[] {
  const list = tools instanceof Map ? [...tools.values()] : [...tools]
  const seen = new Set<string>()
  const concrete: Tool[] = []
  for (const tool of list) {
    if (seen.has(tool.id)) continue
    seen.add(tool.id)
    if (isAutoTool(tool.id) || tool.id === EDIT) continue
    if (toolFitsNode(tool, asset)) concrete.push(tool)
  }
  const { variants, labels } = inGroup(concrete)
  const options: ModelSwitcherOption[] = []
  if (isAutoEligibleKind(asset.kind) && !asset.timeline) {
    options.push({
      id: AUTO_TOOL,
      label: AUTO_TOOL_LABEL,
      hint: AUTO_TOOL_HINT,
      isAuto: true,
      tool: autoToolForKind(asset.kind),
    })
  }
  for (const tool of variants) {
    options.push({
      id: tool.id,
      label: labels.get(tool.id) ?? modelLabel(tool),
      hint: tool.description || undefined,
      isAuto: false,
      tool,
    })
  }
  return options
}

import type { Asset, Tool, ToolField } from "../api/calcifer"
import { AUTO_TOOL, AUTO_TOOL_HINT, AUTO_TOOL_LABEL, findAutoTool, isAutoEligibleKind, isAutoTool } from "./autoRoute"
import { CHARACTER_TOOL, EDIT, TEXT_TOOL } from "./controls"
import { chatField } from "./chat"
import { madeHere, namesItsPackage, toolName } from "./shown"

// A picture, a video or a sound comes in as a file dropped, or a tool that makes it; words come in as Text. There's no list of blank
// boxes (Paul, 11-16: "if you want an image node, just drag an image on there, or drag an image tool on there").
export const OPERATIONS = [
  { key: "image", label: "Image", makes: "image" },
  { key: "upscale_image", label: "Upscale Image", makes: "image" },
  { key: "character", label: "Character", makes: "image" },
  { key: "video", label: "Video", makes: "video" },
  { key: "upscale_video", label: "Upscale Video", makes: "video" },
  { key: "audio", label: "Audio", makes: "audio" },
  { key: "timeline", label: "Video Timeline", makes: "video" },
  { key: "chat", label: "Chat", makes: "text" },
  { key: "text", label: "Text", makes: "text" },
  { key: "text_tool", label: "Text Tools", makes: "text" },
] as const

const OPERATION_KEYS = new Set<string>(OPERATIONS.map((operation) => operation.key))

/** The tools listed, the Video Timeline among them, with Text, which is the page's. */
export const withBuiltIns = (tools: Tool[]): Tool[] => [TEXT_TOOL, CHARACTER_TOOL, ...tools.filter((tool) => tool.id !== TEXT_TOOL.id && tool.id !== CHARACTER_TOOL.id)]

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

/** A tool that changes what it's given, of the kind it makes: declared `edit`/`post_process` role or a required source slot.
 *  A video one is a row of Video called what it does (`modelLabel`). */
export const changes = (tool: Tool) =>
  tool.role === "edit" || tool.role === "post_process" || hasSource(tool.fields, tool.makes)

/** Operations describe the result, driven declaratively by Calcifer's `Tool.category`, `Tool.hidden_in_palette`, and `Tool.role`. */
export function operationOf(tool: Tool): Operation | null {
  if (tool.id === EDIT) return "timeline"
  if (tool.id === CHARACTER_TOOL.id) return "character"
  if (tool.id === TEXT_TOOL.id) return "text"
  if (tool.hidden_in_palette || isAutoTool(tool.id) || madeHere(tool.id)) return null
  if (tool.category && OPERATION_KEYS.has(tool.category)) return tool.category as Operation
  if (tool.makes === "text") return chatField(tool) ? "chat" : "text_tool"
  if (tool.makes === "audio") return "audio"
  if (tool.makes === "image") return tool.role === "upscale" ? "upscale_image" : "image"
  if (tool.makes === "video") return tool.role === "upscale" ? "upscale_video" : "video"
  return null
}

/** A tool's row in its group: its model, its package's title as its description writes it (Calcifer's `title`: MiniMax H3, Qwen-Image-2.1),
 *  and for a video edit what it does too, its model said once: MiniMax H3 Edit beside MiniMax H3. */
export const modelLabel = (tool: Tool) => {
  if (tool.id === EDIT) return "Video Timeline"
  if (isAutoTool(tool.id)) return AUTO_TOOL_LABEL
  // Its package's title says nothing of what it makes of the words: its box calls itself by both, too.
  if (operationOf(tool) === "text_tool") return toolName(tool)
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

/** Listed only while there is a tool for them. */
const ONLY_WITH_TOOLS = new Set<Operation>(["audio", "text_tool"])

/** Stable operation rows; executable choices live in the node's model control. */
export function paletteEntries(tools: Tool[]): PaletteEntry[] {
  const available = withBuiltIns(tools)
  const operations = new Map(available.map((tool) => [tool, operationOf(tool)]))
  return OPERATIONS.flatMap((operation) => {
    const { variants, labels } = inGroup(available.filter((tool) => operations.get(tool) === operation.key))
    if (ONLY_WITH_TOOLS.has(operation.key) && !variants.length) return []
    // A single tool that makes text says its own name: nobody knows what "Text Tools" would do.
    const label = operation.key === "text_tool" && variants.length === 1 ? (labels.get(variants[0].id) ?? operation.label) : operation.label
    return [{ ...operation, label, tool: variants[0], variants, labels }]
  })
}

/** A tool attaches to the kind it produces. Timeline is a removable video tool; `cozy/auto` fits image, video, and audio nodes. */
export function toolFitsNode(tool: Tool, asset: Pick<Asset, "kind">): boolean {
  if (tool.id === TEXT_TOOL.id || tool.id === CHARACTER_TOOL.id) return false
  if (isAutoTool(tool.id)) return isAutoEligibleKind(asset.kind)
  if (tool.hidden_in_palette) return false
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
 *   (excluding Video Timeline editors and text nodes), sourced from Calcifer's `/v1/tools` descriptor.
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
  const autoTool = isAutoEligibleKind(asset.kind) && !asset.timeline ? findAutoTool(tools, asset.kind) : undefined
  if (autoTool) {
    options.push({
      id: AUTO_TOOL,
      label: autoTool.label || AUTO_TOOL_LABEL,
      hint: AUTO_TOOL_HINT,
      isAuto: true,
      tool: autoTool,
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

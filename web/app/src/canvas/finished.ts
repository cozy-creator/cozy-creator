import type { Tool, ToolField } from "../api/calcifer"
import { isAutoTool, lookupTool } from "./autoRoute"
import { madeHere, shownOf, toolName } from "./shown"
import type { NodeRecord } from "./state"

/** What can be done with a finished picture, clip or sound: one button, whatever tool does it (cl-1912). */
export interface TakeAction {
  label: string
  does: string
  tool: Tool
  /** Where that take goes. */
  field: string
  /** It makes another take of the same box; else a box of its own. */
  same: boolean
  /** The settings that its package gives it. */
  sets: Record<string, unknown>
}

/** What's being asked for of take `number` of a box, and where on the screen. */
export interface Acting {
  name: string
  number: number
  action: TakeAction
  x: number
  y: number
}

const MEDIA = ["image", "video", "audio"]

/** The file that `tool` can't begin without, of `kind`. */
const needs = (tool: Tool, kind: string): ToolField | undefined => tool.fields.find((field) => field.type === "slot" && field.required && field.accept === kind)

/** An upscale stands beside its take, as another run of it: no take of its own. */
export const upscales = (tool: Tool): boolean => tool.role === "upscale"

/** Whether `tool` only works on something finished: it's a button there, no model of a box. One that makes something else of a file, a video from its first
 *  picture, is both. */
export const finishes = (tool: Tool): boolean =>
  Boolean(tool.function) && (tool.workflows?.length ? tool.workflows.some((flow) => flow.on_take) : MEDIA.includes(tool.makes) && Boolean(needs(tool, tool.makes)))

/** The best of several tools that do the same: the box's own model's, else the best ranked, else the first listed. */
const better = (own: string | undefined) => (a: Tool, b: Tool) =>
  Number(b.package === own) - Number(a.package === own) || (b.router_priority ?? 0) - (a.router_priority ?? 0)

/** The buttons on something finished of `kind` (`character` too), in a box whose model is `own`'s. */
export function takeActions(kind: string, tools: Iterable<Tool>, own?: string): TakeAction[] {
  const found = new Map<string, TakeAction[]>()
  for (const tool of tools) {
    const flow = tool.function ? tool.workflows?.find((held) => held.on_take) : undefined
    // One that no word asks for goes by what it can't begin without, a package listed as a model too.
    if (!flow && (tool.hidden_in_palette || madeHere(tool.id) || isAutoTool(tool.id))) continue
    const field = flow ? (flow.kinds.includes(kind) ? flow.field : undefined) : needs(tool, kind)?.field
    if (!field) continue
    const label = flow ? tool.label : toolName(tool)
    const key = flow ? flow.keyword.toLowerCase() : tool.id
    found.set(key, [...(found.get(key) ?? []), { label, does: flow?.does || tool.description || label, tool, field, same: tool.makes === kind, sets: flow?.sets ?? {} }])
  }
  const rank = better(own)
  const best = [...found.values()].map((actions) => actions.sort((a, b) => rank(a.tool, b.tool))[0])
  return best.sort((a, b) => Number(b.same) - Number(a.same) || a.label.localeCompare(b.label))
}

const known = new WeakMap<Map<string, Tool>, Map<string, TakeAction[]>>()

/** The buttons on the finished take that `view` shows, or on its take `number`: none while it shows something unfinished. */
export function actionsOn(view: NodeRecord, tools: Map<string, Tool>, number?: number): TakeAction[] {
  const { asset } = view
  if (!asset || asset.kind === "text") return []
  const shown = number === undefined ? shownOf(view, Boolean(asset.fields?.character)) : asset.prefixes?.find((take) => take.number === number && !take.failure)?.main
  if (!shown) return []
  const kind = asset.fields?.character ? "character" : asset.kind
  const own = asset.tool ? (lookupTool(tools, asset.tool, asset.kind)?.package ?? asset.tool) : undefined
  const kept = known.get(tools) ?? new Map<string, TakeAction[]>()
  known.set(tools, kept)
  const key = `${kind} ${own ?? ""}`
  const found = kept.get(key) ?? takeActions(kind, tools.values(), own)
  kept.set(key, found)
  return found
}

/** What a picture or a video of so many pixels is called, as on the take once it's made (Calcifer's `size_called`): `2K`. None below that. */
export function sizeCalled(pixels: number): string | undefined {
  const wide = Math.sqrt((pixels * 16) / 9)
  return wide >= 2900 ? `${Math.floor((wide + 512) / 1024)}K` : wide >= 2000 ? "2K" : undefined
}

/** The size an upscale by `tool` asks for, offered as 2K and 4K, as far as the tool goes: some count in lines, some in megapixels. */
export function sizeField(tool: Tool): ToolField | undefined {
  const field = tool.fields.find((held) => ["resolution", "to", "megapixels"].includes(held.field) && (held.type === "choice" || held.type === "number"))
  if (!field) return undefined
  const pixels = (option: unknown) => (typeof option === "number" ? option * 1e6 : Number.parseInt(String(option), 10) ** 2 * (16 / 9))
  const all = field.type === "choice" ? (field.options ?? []) : [4, 8].filter((size) => size >= (field.min ?? 0) && size <= (field.max ?? size))
  const named = all.flatMap((option) => (sizeCalled(pixels(option)) ? [[option, sizeCalled(pixels(option))!] as const] : []))
  if (!named.length) return field
  const options = named.map(([option]) => option) as NonNullable<ToolField["options"]>
  const words = Object.fromEntries(named.map(([option, word]) => [String(option), word]))
  return { ...field, type: "choice", label: "Size", options, words, unit: undefined, default: options.some((option) => option === field.default) ? field.default : options[0] }
}

/** `take` in `field` of `tool`, with what was typed there: a mention before the words of a prompt. */
export function takeIn(tool: Tool, field: string, take: string, typed: Record<string, unknown> = {}): Record<string, unknown> {
  const prompt = tool.fields.find((held) => held.field === field)?.type === "prompt"
  const words = prompt && typeof typed[field] === "string" ? typed[field].trim() : ""
  return { ...typed, [field]: words ? `${take} ${words}` : take }
}

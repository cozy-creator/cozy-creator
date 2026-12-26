import type { ChosenBy, ChosenSetting, Tool, ToolField } from "../api/calcifer"
import { empty, fieldsOf, mainText, optionWord } from "./controls"
import { ratioWords } from "./ratios"
import { ratioOf, valueIn } from "./shown"
import type { NodeRecord } from "./state"

/** A setting as a person reads it: `15 s`, `4 MP`, `16:9`, `Audio: Mute`. */
export function settingWords(field: ToolField, value: unknown): string {
  if (field.type === "shape" && ratioOf(value)) return ratioWords(value as string)
  if (typeof value === "number" && (field.unit || field.field === "megapixels")) return `${Math.round(value * 100) / 100} ${field.unit ?? "MP"}`
  return `${field.label}: ${typeof value === "boolean" ? (value ? "on" : "off") : optionWord(field, value)}`
}

/** `settings` as a line of them: what one phrase of the person turned, such as both of H3's sound switches, is one, in their words. */
export function grouped(settings: Setting[]): { words: string; said?: string; held: Setting[] }[] {
  const line: { words: string; said?: string; held: Setting[] }[] = []
  for (const setting of settings) {
    const turned = typeof setting.value === "boolean" && setting.said ? setting.said : undefined
    const same = turned && line.find((one) => one.words === turned)
    if (same) same.held.push(setting)
    else line.push({ words: turned ?? settingWords(setting.field, setting.value), said: setting.said, held: [setting] })
  }
  return line
}

/** A setting that the rewriter may choose, as a render would send it now, and who says so: `said` are the person's words it was read from. */
export interface Setting {
  field: ToolField
  value: unknown
  by: ChosenBy
  said?: string
}

interface Rewrite {
  basis?: string
  chosen?: Record<string, ChosenSetting>
  /** Set by hand when it was written, so the rewriter wasn't asked about them. */
  unasked?: string[]
}

/** Whether the saved prompt is what's typed: until it is, a rewrite of it says nothing about the words now. */
export function promptSaved(view: NodeRecord, tools: Map<string, Tool>): boolean {
  const field = view.asset && mainText(fieldsOf(view.asset, tools))?.field
  return !field || String(valueIn(view, field) ?? "").trim() === String(view.asset?.fields?.[field] ?? "").trim()
}

/** What the box's rewrite chose for the prompt as it stands. None: no rewrite of these words. */
export function chosenOf(view: NodeRecord): Rewrite["chosen"] | undefined {
  const basis = view.asset?.basis
  const held = basis ? Object.values((valueIn(view, "enhanced") ?? {}) as Record<string, Rewrite>).find((rewrite) => rewrite.basis === basis) : undefined
  if (!held) return undefined
  // Set by hand to something else since, or given back to Auto: a render asks for new words, and so does the page (`EnhancedPrompt::fits`).
  const set = (name: string) => valueIn(view, name)
  const chosen = held.chosen ?? {}
  const fits = Object.entries(chosen).every(([name, { value }]) => empty(set(name)) || set(name) === value) && (held.unasked ?? []).every((name) => !empty(set(name)))
  return fits ? chosen : undefined
}

export function settingsOf(view: NodeRecord, tools: Map<string, Tool>): Setting[] {
  if (!view.asset) return []
  const chosen = promptSaved(view, tools) ? chosenOf(view) : undefined
  return fieldsOf(view.asset, tools).flatMap((field): Setting[] => {
    if (!field.inferable) return []
    const value = valueIn(view, field.field)
    if (!empty(value)) return [{ field, value, by: "person" }]
    const read = chosen?.[field.field]
    if (read) return [{ field, value: read.value, by: read.said ? "words" : "rewriter", said: read.said }]
    return empty(field.usual) ? [] : [{ field, value: field.usual, by: "default" }]
  })
}

import type { Tool } from "../api/calcifer"

/** A LoRA or a fine-tune on a box, as its file says it. */
export interface AddOn {
  ref: string
  lora: boolean
  /** The model it's under in `models`. None: it's in `lora`, and goes on the box's model. */
  slot?: string
  strength: number
}

/** What a checkpoint can go on in what a tool runs. One for now. */
export const modelsOf = (tool: Tool | undefined) => tool?.models?.length ? tool.models : tool?.model ? [tool.model] : []

type Entry = Record<string, unknown>
type Fields = Record<string, unknown>

const isEntry = (value: unknown): value is Entry => typeof value === "object" && value !== null && !Array.isArray(value)
const slotsOf = (models: unknown): Record<string, Entry> => (isEntry(models) ? (Object.fromEntries(Object.entries(models).filter(([, held]) => isEntry(held))) as Record<string, Entry>) : {})
const refOf = (entry: unknown) => (isEntry(entry) && typeof entry.ref === "string" ? entry.ref : null)

const lorasIn = (list: unknown, slot?: string): AddOn[] =>
  (Array.isArray(list) ? list : []).flatMap((entry) => {
    const ref = refOf(entry)
    return ref ? [{ ref, lora: true, slot, strength: Number(entry.strength ?? 1) }] : []
  })

/** What a box's `lora` and `models` hold, its fine-tune first. */
export function addOnsOf(lora: unknown, models: unknown): AddOn[] {
  const slots = Object.entries(slotsOf(models))
  return [
    ...slots.flatMap(([slot, held]): AddOn[] => {
      const ref = refOf(held)
      return ref ? [{ ref, lora: false, slot, strength: 1 }] : []
    }),
    ...slots.flatMap(([slot, held]) => lorasIn(held.lora, slot)),
    ...lorasIn(lora),
  ]
}

/** The fields with `addOn` changed by `to`, or with no answer taken off. What else they say stays as it's written. */
function changed(addOn: AddOn, lora: unknown, models: unknown, to: (entry: Entry) => Entry | null): Fields {
  const inList = (list: unknown) => {
    const kept = (Array.isArray(list) ? list : []).flatMap((entry) => (refOf(entry) === addOn.ref ? (to(entry) ?? []) : [entry]))
    return kept.length ? kept : null
  }
  if (!addOn.slot) return { lora: inList(lora) }
  const { [addOn.slot]: held = {}, ...others } = slotsOf(models)
  const { ref: _, lora: loras, ...rest } = held
  const next = { ...rest, ...(addOn.lora ? { ...(_ === undefined ? {} : { ref: _ }), lora: inList(loras) } : loras === undefined ? {} : { lora: loras }) }
  const left = Object.fromEntries(Object.entries(next).filter(([, value]) => value !== null))
  const slots = Object.keys(left).length ? { ...others, [addOn.slot]: left } : others
  return { models: Object.keys(slots).length ? slots : null }
}

export const takenOff = (addOn: AddOn, lora: unknown, models: unknown) => changed(addOn, lora, models, () => null)


/** A checkpoint's own word: `hf://a/b` and `a/b@1.0` are `b`. */
export const wordOf = (ref: string) => (ref.split("://").pop() ?? ref).split("@")[0].split("/").filter(Boolean).pop()?.replace(/\.safetensors$/, "") ?? ref

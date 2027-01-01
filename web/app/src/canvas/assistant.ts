import type { Client, WriteInTurn } from "../api/client"
import type { Asset, Called, MessageNow } from "../api/calcifer"
import type { Pasted } from "./pasted"

// The project's one assistant (cl-1926) as Calcifer keeps it (cl-1925): its thread is a chat box's row that isn't drawn on the canvas. All that
// the page knows of how it's kept and written to is here.

/** Where somebody was as they wrote: a box and what of it was on screen, or the boxes selected on the canvas, by their ids. */
export interface At {
  readonly box?: string
  /** A take's or a draft's id. */
  readonly take?: string
  readonly selected?: readonly string[]
}

export interface AssistantNow {
  /** What a person calls its model: `Qwen4`. */
  readonly title?: string
  /** Why it can't work here, and what would help. */
  readonly cannot?: { readonly code: string; readonly message: string; readonly remedy?: string }
}

/** A message on its way: shown until its row says it. */
export interface Telling {
  readonly take: string
  readonly text: string
  readonly pasted: Pasted
  readonly at?: At
}

/** A box that a call made, changed or rendered, called `name` then, and the takes of it that it started. */
export interface Made {
  readonly box: string
  readonly name: string
  readonly takes?: readonly string[]
}

export const madeBy = (call: Called): readonly Made[] => (call as { made?: readonly Made[] }).made ?? []

/** What each of `calls` shows for what it made: each take, else the box itself, unless a later one shows it anew. By the call and not its id:
 *  models count theirs from one again in each answer. */
export function shownFor(calls: readonly Called[]): ReadonlyMap<Called, readonly { box: string; name: string; take?: string }[]> {
  const later = new Set<string>()
  return new Map([...calls].reverse().map((call) => {
    // What it stopped has its card where that was begun.
    if (call.name === "cancel_render") return [call, []]
    const made = madeBy(call)
    const cards = made.flatMap(({ box, name, takes }) => (takes?.length ? takes.map((take) => ({ box, name, take })) : later.has(box) ? [] : [{ box, name }]))
    for (const { box } of made) later.add(box)
    return [call, cards]
  }))
}

/** The takes of a talk that aren't deleted if they aren't there: it stopped them by itself, or its person did. */
export function stoppedBy(turns: readonly { readonly calls?: readonly Called[]; readonly stopped?: readonly string[] }[]): ReadonlySet<string> {
  const own = turns.flatMap((turn) => turn.calls ?? []).filter((call) => call.name === "cancel_render")
  return new Set([...own.flatMap(madeBy).flatMap((made) => made.takes ?? []), ...turns.flatMap((turn) => turn.stopped ?? [])])
}

const own = (calls: readonly Called[] | undefined) => (calls ?? []).filter((call) => call.own)
const given = (call: Pick<Called, "arguments">): { name?: unknown; names?: unknown } => { try { return JSON.parse(call.arguments) ?? {} } catch { return {} } }
/** The boxes a call is about, by what they were called. */
export const boxesOf = (call: Pick<Called, "arguments">): string[] => [given(call).name, given(call).names].flat().filter((name): name is string => typeof name === "string")

/** What it's looking up, as long as that lasts. None: what it does shows by itself. */
export function lookingAt(call: Pick<Called, "name" | "arguments"> | undefined): string | undefined {
  if (!call) return undefined
  const [box] = boxesOf(call)
  if (call.name === "read_box" || call.name === "look_at") return `Looking at ${box ?? "a box"}…`
  return ["list_", "grep_", "explain_"].some((does) => call.name.startsWith(does)) ? "Looking around…" : undefined
}

/** What it's writing: a call that isn't whole yet, by its name and what is known of its arguments. None: it isn't said. */
export function writingNow(call: Pick<Called, "name" | "arguments"> | undefined): string | undefined {
  if (!call) return undefined
  const [box] = boxesOf(call)
  if (call.name === "write_box" || call.name === "edit") return `Writing ${box ?? "a box"}…`
  return call.name === "plan_timeline" ? `Planning ${box ?? "a film"}…` : lookingAt(call)
}

/** What it really did for a message, a line for each call, in Cozy's words and not the model's; and what it was to do and in the end didn't: a call
 *  that failed, and none like it did it later. What it only looked up isn't told, nor a render: its takes have cards, one that failed says so
 *  there, and the one its person said no to they know of. */
export function whatItDid(calls: readonly Called[]): string[] {
  const did = own(calls)
  const told = did.filter((call, at) => call.did && call.name !== "render" && !lookingAt(call) &&
    !(call.failed && did.slice(at + 1).some((later) => !later.failed && later.did && later.name === call.name && boxesOf(call).every((name) => boxesOf(later).includes(name)))))
  return [...new Set(told.map((call) => call.did!))]
}

/** Whether take `take` of `box`, called `name`, is one the assistant started, or is making now: `row` is its own. */
export function madeByAssistant(row: Asset | undefined, box: string, name: string, take: string): boolean {
  const calls = (row?.prefixes ?? []).flatMap((answer) => own(answer.calls).map((call) => ({ call, answer: answer.id })))
  return calls.some(({ call, answer }) => (call.name !== "cancel_render" && madeBy(call).some((made) => made.box === box && made.takes?.includes(take))) ||
    (!call.did && call.name === "render" && boxesOf(call).includes(name) && row!.work?.some((work) => !work.asks && work.answer === answer)))
}

export const isAssistant = (asset: Asset | null | undefined): boolean => Boolean(asset && "assistant" in asset && asset.assistant)

export const assistantQuery = (client: Client, project: string) => ({
  queryKey: ["assistant", project],
  queryFn: ({ signal }: { signal: AbortSignal }) => client.assistant(project, signal),
})

export const tellAssistant = (client: Client, project: string, { take, text, pasted, at }: Telling, write: WriteInTurn): Promise<MessageNow[]> =>
  client.tellAssistant(project, { take, text, ...(pasted.length ? { pasted } : {}), ...(at ? { at } : {}), on: [] }, write)

/** Whether its row `asset` has heard the message that take `take` answers. */
export const heard = (asset: Asset, take: string): boolean =>
  [...(asset.takes ?? []), ...(asset.prefixes ?? [])].some((one) => one.id === take) || Boolean(asset.messages?.some((one) => one.take === take))

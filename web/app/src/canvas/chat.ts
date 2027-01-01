import type { Called, ErrorBody, MessageNow, Question, SummaryNow, SumNow, Tool, ToolField } from "../api/calcifer"
import type { Pasted } from "./pasted"
import type { NodeRecord } from "./state"

// A chat (cl-1462): a box whose tool reads `messages`. Each of its versions is one turn, the question and its answer, and goes on from the
// version `after` names. Asking again or editing a question answers beside the first, so a chat is a tree, shown one branch at a time.

/** A question asked from this page. It stays until its answer lands, so one refused, or stopped before a word of it, isn't lost. */
export interface Sent {
  readonly take: string
  readonly asked: Question
  readonly after?: string
  /** The newest version there was when it was asked. */
  readonly at: number
  readonly failure?: ErrorBody
}

/** What a chat box shows and has asked. */
export interface ChatUi {
  /** The turn whose newest branch it shows, by id. None: the newest of all. */
  readonly end?: string
  /** A conversation being opened: nothing said in it yet. */
  readonly fresh?: boolean
  readonly sent?: readonly Sent[]
  /** What this page put in line, until Calcifer says it's there, and what it took back, until it says that it's gone. */
  readonly line?: readonly MessageNow[]
  readonly back?: readonly string[]
  /** The turn whose question, or the message in line, being written again in the composer, and what was being typed there. */
  readonly editing?: { readonly turn?: string; readonly message?: string; readonly typed: string; readonly pasted?: Pasted }
  /** What of the words in the composer was pasted. */
  readonly pasted?: Pasted
}

export interface Turn {
  /** Its version's id, the take's that makes it. */
  id: string
  /** None: a version made before the box held a conversation. */
  asked?: Question
  after?: string
  /** The summary the model reads from here in place of the messages before it, when it no longer reads all of them (cl-1543). */
  summary?: SummaryNow
  /** That's being written, and the question waits for it. */
  summing?: SumNow
  /** Why the messages up to here couldn't be summed up. */
  unsummed?: string
  /** The GPU that answered had no room for all of it, and it isn't summed up. */
  slow?: boolean
  /** With more free RAM it could get longer before it's summed up. */
  shortOfRam?: boolean
  /** Once it landed. */
  number?: number
  answer?: string
  /** The functions its answer calls. Calcifer does Cozy's own; who asked does any other. */
  calls?: readonly Called[]
  /** Its answer isn't on this computer. */
  absent?: boolean
  /** Why its answer ends early: `stopped`, `length` or `capacity`. */
  cut?: string
  failure?: ErrorBody
  /** Why the chat stopped working on the project here. */
  ended?: string
  /** Takes of its own renders that its person stopped. */
  stopped?: string[]
  run?: number
  /** Being answered, or waiting to be. */
  live?: boolean
  /** It waits for a machine to be up. */
  waits?: boolean
}

/** Whether something can be said after `turn`: it answered, or failed partway with some of its answer. */
export const answered = (turn: Turn): boolean => turn.number !== undefined && (!turn.failure || Boolean(turn.answer)) && turn.asked !== undefined

/** Whether the chat went on to `turn` by itself, from what its last answer's calls did (cl-1486): no one asked it. */
export const wentOn = (turn: Turn): boolean => turn.after !== undefined && !turn.asked?.text.trim() && !turn.asked?.files?.length && !turn.asked?.returned?.length

/** The question field of a tool that holds a conversation. */
export const chatField = (tool: Tool | undefined): ToolField | undefined =>
  tool?.fields.some((field) => field.role === "chat_history" || (field.field === "messages" && field.type === "group" && field.list))
    ? tool.fields.find((field) => (field.role === "prompt" || field.type === "prompt") && !field.hidden)
    : undefined

/** Every turn of a box, oldest first. */
export function turnsOf(view: NodeRecord): Turn[] {
  const placed: { at: number; turn: Turn }[] = []
  for (const version of view.asset?.prefixes ?? []) {
    if (!version.id) continue
    const cut = version.main?.metadata?.cut_short
    placed.push({
      at: version.number,
      turn: {
        id: version.id,
        asked: version.asked ?? undefined,
        after: version.after ?? undefined,
        summary: version.summary ?? undefined,
        unsummed: version.unsummed ?? undefined,
        slow: version.slow || undefined,
        shortOfRam: version.short_of_ram || undefined,
        number: version.number,
        answer: version.main?.text ?? undefined,
        calls: version.calls?.length ? version.calls : undefined,
        absent: version.main?.absent,
        cut: typeof cut === "string" ? cut : undefined,
        failure: version.failure ?? undefined,
        ended: version.ended || undefined,
        stopped: version.stopped,
        run: version.run ?? undefined,
      },
    })
  }
  const held = new Set(placed.map(({ turn }) => turn.id))
  const sent = new Map(view.ui.chat?.sent?.map((one) => [one.take, one]))
  const last = Number.MAX_SAFE_INTEGER
  for (const take of view.asset?.takes ?? []) {
    const own = sent.get(take.id)
    const asked = take.asked?.cut && own ? { ...take.asked, text: own.asked.text, cut: false } : (take.asked ?? own?.asked)
    if (held.has(take.id) || !asked) continue
    held.add(take.id)
    placed.push({ at: last, turn: { id: take.id, asked, after: (take.asked ? take.after : own?.after) ?? undefined, run: take.run ?? undefined, summary: take.summary ?? undefined, summing: take.summing ?? undefined, live: true } })
  }
  const waits = view.ui.waiting?.take
  const going = view.render.kind === "queued" || view.render.kind === "streaming" ? view.render.takes : []
  for (const one of sent.values()) {
    if (held.has(one.take)) continue
    const live = one.take === waits || (!one.failure && going.some((take) => take.id === one.take))
    placed.push({ at: live ? last : one.at + 0.5, turn: { id: one.take, asked: one.asked, after: one.after, failure: one.failure, live, waits: one.take === waits } })
  }
  return placed.sort((a, b) => a.at - b.at).map(({ turn }) => turn)
}

/** The takes `view` has: asked, or a version by now. */
const takesOf = (view: NodeRecord) => new Set([...(view.asset?.prefixes ?? []), ...(view.asset?.takes ?? [])].map((one) => one.id))

/** `chat` without what its row in `view` says by now. The same one, if that's nothing. */
export function heardOf(view: NodeRecord, chat: ChatUi): ChatUi {
  const [takes, told] = [takesOf(view), new Set(view.asset?.messages?.map((one) => one.take))]
  const landed = new Set(view.asset?.prefixes?.map((version) => version.id))
  const sent = chat.sent?.filter((one) => !landed.has(one.take))
  const line = chat.line?.filter((one) => !told.has(one.take) && !takes.has(one.take))
  const back = chat.back?.filter((take) => told.has(take))
  return sent?.length === chat.sent?.length && line?.length === chat.line?.length && back?.length === chat.back?.length ? chat : { ...chat, sent, line, back }
}

/** The messages in line in the conversation `said`, one of `turns`, in the order they go (cl-1743). One that opens a conversation, or went on
 *  from what isn't there any more, is shown wherever one looks; one that waits for its person, also where the turn before it was asked anew. */
export function lineOf(view: NodeRecord, turns: Turn[], said: Turn[]): MessageNow[] {
  const chat = heardOf(view, view.ui.chat ?? {})
  const all = [...(view.asset?.messages ?? []), ...(chat.line ?? [])].filter((one) => !chat.back?.includes(one.take))
  const here = new Set(said.map((turn) => turn.id))
  const there = new Set(turns.map((turn) => turn.id).filter((id) => !here.has(id)))
  const anew = (id: string) => {
    const turn = turns.find((one) => one.id === id)
    return turn !== undefined && beside(said, turn).some((other) => turn.after !== undefined || other.asked?.text === turn.asked?.text)
  }
  return all.filter(({ take, after, held }) => {
    const elsewhere = Boolean(after && there.has(after) && !(held && anew(after)))
    if (elsewhere) there.add(take)
    return !elsewhere
  })
}

/** Those of `line` that are asked by themselves: none that waits for its person, nor one behind it. */
export function moving(line: MessageNow[]): MessageNow[] {
  const stuck = new Set<string>()
  return line.filter(({ take, after, held }) => {
    if (held || (after && stuck.has(after))) stuck.add(take)
    return !stuck.has(take)
  })
}

/** The turns up to `end`, the first first. `cut`: what came before them was deleted. */
export function branch(turns: Turn[], end: string | undefined): { turns: Turn[]; cut: boolean } {
  const byId = new Map(turns.map((turn) => [turn.id, turn]))
  const said: Turn[] = []
  let next = end === undefined ? undefined : byId.get(end)
  while (next && !said.includes(next)) {
    said.push(next)
    if (next.after === undefined) break
    next = byId.get(next.after)
  }
  return { turns: said.reverse(), cut: Boolean(said[0]?.after !== undefined && !byId.has(said[0].after!)) }
}

/** The turns that answer in the same place as `turn`, itself among them. */
export const beside = (turns: Turn[], turn: Turn): Turn[] => turns.filter((other) => other.after === turn.after)

/** The newest turn that goes on from `id`, however many after it; `id` itself when none does. */
export function newestFrom(turns: Turn[], id: string): string {
  const from = new Set([id])
  let newest = id
  for (const turn of turns) {
    if (turn.after === undefined || !from.has(turn.after)) continue
    from.add(turn.id)
    newest = turn.id
  }
  return newest
}

/** The turn a box's shown branch ends at. */
export function endOf(turns: Turn[], chat: ChatUi | undefined): string | undefined {
  if (chat?.fresh) return undefined
  return turns.some((turn) => turn.id === chat?.end) ? newestFrom(turns, chat!.end!) : turns.at(-1)?.id
}

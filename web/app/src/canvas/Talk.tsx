import { type ReactNode, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { useConnection } from "../app/Connection"
import type { Called, ErrorBody, MessageNow, Question, Returned, RunEvent, SummaryNow, SumNow } from "../api/calcifer"
import { holdThinking } from "../api/events"
import { projectQuery } from "../api/queries"
import { plain } from "../panels/common"
import { follow } from "../panels/follow"
import { settled } from "../panels/runs/words"
import { formatRenderFailure } from "../ui/errorCopy"
import { Icon } from "../ui/Icon"
import { Markdown } from "../ui/Markdown"
import { type Turn, wentOn } from "./chat"
import { Asks, Changed, Did } from "./ChatWork"
import { useCanvasStore } from "./context"
import { Thumb, useWords, useWriting } from "./Media"
import { RunFace } from "./RunFace"
import { type NodeRecord, suppressedTakesOf } from "./state"
import { streamedWords } from "./streamed"
import { chipWords, withMentions } from "./text"
import "./ChatCard.css"

// A talk with a model as its turns are shown: what a chat box in Focus and the assistant's bar have in common.

export const CUT: Record<string, string> = {
  stopped: "You stopped this answer here.",
  length: "This answer reached its length limit. You can raise the limit in Settings, or ask it to go on.",
  capacity: "This answer stops here because the conversation is as long as the model can read. Ask it to go on, and it sums up the older messages first.",
  memory: "The GPU ran out of memory here. Ask it to go on, or first close what else uses the GPU.",
}

/** What turn `id`'s run thinks before it answers, as it comes, the call it's writing, and what it last warned of, such as why it's slow. Heard to the run's
 *  end: its answer comes on another stream, which can be ahead. */
function useThinking(id: string | undefined, run: number | undefined): { thinking?: string; warning?: string; call?: { name: string; arguments: string } } {
  const { client } = useConnection()
  const store = useCanvasStore()
  const project = store.projectId
  const [, heard] = useState(0)
  const [warned, setWarned] = useState<{ id: string; warning: string }>()
  const [call, setCall] = useState<{ id: string; name: string; arguments: string }>()
  useEffect(() => {
    if (!id || run === undefined || !project) return
    const stop = new AbortController()
    let after = 0
    let ended = false
    let attempt = -1
    let text = ""
    let timer: ReturnType<typeof setTimeout> | undefined
    const keep = () => {
      timer = undefined
      store.keepThought(id, text)
    }
    const show = () => {
      keep()
      heard((n) => n + 1)
    }
    void follow(
      stop.signal,
      () => {
        // Opened again, it tells what was thought so far first.
        attempt = -1
        return client.runEvents({ project, run }, after, stop.signal)
      },
      (data) => {
        let event: RunEvent
        try { event = JSON.parse(data) as RunEvent } catch { return }
        if ("sequence_number" in event) after = Math.max(after, event.sequence_number)
        if (event.type === "run.completed" || event.type === "run.failed" || event.type === "run.canceled") ended = true
        if (event.type === "run.log" && event.level === "warning") setWarned({ id, warning: plain(event.text) })
        if (event.type === "call.writing") setCall({ id, name: event.name, arguments: event.arguments })
        if (event.type !== "reasoning_text.delta") return
        if (event.attempt !== attempt) {
          attempt = event.attempt
          text = ""
        }
        text += event.delta
        timer ??= setTimeout(show, 50)
      },
      () => ended,
      () => {},
      holdThinking,
    )
    return () => {
      stop.abort()
      clearTimeout(timer)
      if (timer !== undefined) keep()
    }
  }, [client, store, project, id, run])
  return { thinking: id && store.thoughtOf(id), warning: warned?.id === id ? warned?.warning : undefined, call: call?.id === id ? call : undefined }
}

/** `words` laid out as JSON when they are, else as they are. */
function laidOut(words: string): string {
  try { return JSON.stringify(JSON.parse(words), null, 2) } catch { return words }
}

/** What the functions `calls` names returned, as the model was told. */
export function Returns({ calls, returned }: { calls: readonly Called[] | undefined; returned: readonly Returned[] }) {
  return returned.map((one) => (
    <div key={one.call} className="chat-call" data-returned>
      <p><code>{calls?.find((call) => call.id === one.call)?.name ?? "A function"}</code> returned</p>
      <pre>{laidOut(one.output)}</pre>
    </div>
  ))
}

/** The functions an answer calls that its app does. With `onReturn`, what each returned can be written. */
export function Calls({ calls, onReturn }: { calls: readonly Called[]; onReturn?: (returned: Returned[]) => void }) {
  const [typed, setTyped] = useState<Record<string, string>>({})
  const ready = calls.every((call) => typed[call.id]?.trim())
  return (
    <form className="chat-calls" onSubmit={(event) => {
      event.preventDefault()
      if (ready) onReturn?.(calls.map((call) => ({ call: call.id, output: typed[call.id]! })))
    }}>
      {calls.map((call) => (
        <div key={call.id} className="chat-call">
          <p>Called <code>{call.name}</code></p>
          <pre>{laidOut(call.arguments)}</pre>
          {onReturn && (
            <textarea
              className="field area"
              rows={2}
              aria-label={`What ${call.name} returned`}
              placeholder={`What ${call.name} returned`}
              value={typed[call.id] ?? ""}
              onChange={(event) => setTyped({ ...typed, [call.id]: event.target.value })}
            />
          )}
        </div>
      ))}
      {onReturn && (
        <p className="chat-return">
          <span>Cozy doesn't run your functions. Write what {calls.length > 1 ? "each" : "it"} returned to go on.</span>
          <button type="submit" className="run" disabled={!ready}>Send</button>
        </p>
      )}
    </form>
  )
}

/** A file as a chat shows it, or that it was deleted for good since (cl-1967). */
function Shown({ sha256, width }: { sha256: string; width: number }) {
  const { client, stream } = useConnection()
  const id = useCanvasStore().projectId
  const { data: deleted } = useQuery({ ...projectQuery(client, stream, id ?? ""), enabled: Boolean(id), select: (state) => state.deleted_files?.includes(sha256) })
  return deleted ? <span className="media-note">Deleted</span> : <Thumb sha256={sha256} cardWidth={width} exact />
}

/** What was asked: its words, each mention a chip, and the files it mentions as they were sent. */
export function Asked({ name, asked }: { name: string; asked: Pick<Question, "text" | "files" | "cut"> }) {
  const toolFields = useCanvasStore().toolFieldsOf(name)
  return (
    <div className="chat-asked">
      {asked.files?.length ? (
        <div className="chat-files">
          {asked.files.map((sha256, at) => <Shown key={`${sha256}:${at}`} sha256={sha256} width={160} />)}
        </div>
      ) : null}
      <p>
        {withMentions(asked.text).map((part, at) => (part.mention ? <span key={at} className="chip">{chipWords(part.text.slice(1, -1), toolFields)}</span> : part.text))}
        {asked.cut && "…"}
      </p>
    </div>
  )
}

/** A line that opens to `text`: what was thought, open while it's `live`, or what older messages were summed up to. */
function Aside({ line, text, live, summary, children }: { line: string; text: string; live?: boolean; summary?: boolean; children?: ReactNode }) {
  const [open, setOpen] = useState<boolean>()
  const shown = open ?? Boolean(live)
  return (
    <div className="chat-thoughts" data-live={live || undefined} data-summary={summary || undefined}>
      <button type="button" aria-expanded={shown} onClick={() => setOpen(!shown)}>
        <Icon name="forward" />
        {line}
      </button>
      {shown && <div className="chat-thought"><Markdown text={text.trim()} />{children}</div>}
    </div>
  )
}

/** Where the model stops reading older messages, what it reads instead, and the files in them it doesn't see any more. */
export function Summary({ text, unseen = [], shortOfRam }: SummaryNow & { shortOfRam?: boolean }) {
  const files = unseen.length === 1 ? `one ${unseen[0]!.kind}` : unseen.every((file) => file.kind === unseen[0]!.kind) ? `${unseen.length} ${unseen[0]?.kind}s` : `${unseen.length} files`
  const line = `From here the model reads a summary of the older messages${unseen.length ? `, and no longer sees ${files}` : ""}${shortOfRam ? ", as there was too little free RAM for a longer conversation" : ""}`
  return (
    <Aside line={line} text={text} summary>
      {unseen.length > 0 && (
        <ul className="chat-unseen" aria-label="What the model no longer sees">
          {unseen.map((file) => <li key={file.sha256}><Shown sha256={file.sha256} width={72} />{file.name}</li>)}
        </ul>
      )}
    </Aside>
  )
}

const wordsIn = new Intl.Segmenter(undefined, { granularity: "word" })

/** Older messages being summed up, with how much of that is written. */
function SummingUp({ view, sum, shortOfRam, children }: { view: NodeRecord; sum: SumNow; shortOfRam?: boolean; children?: ReactNode }) {
  const written = useWords(view, sum.run ?? undefined)
  const count = useMemo(() => [...wordsIn.segment(written ?? "")].filter((part) => part.isWordLike).length, [written])
  return (
    <p className="chat-note" data-summing>
      Summing up the older messages{shortOfRam ? ", as there's too little free RAM for a longer conversation" : " to fit the model"}…{count > 0 && ` ${count} ${count === 1 ? "word" : "words"} so far.`}
      {children}
    </p>
  )
}

/** A message in line, and what can be done with it. */
export function Waits({ name, message, first, onSend, onChange, onBack }: { name: string; message: MessageNow; first: boolean; onSend(): void; onChange?(): void; onBack(): void }) {
  return (
    <li data-message={message.take} data-held={message.held || undefined}>
      <Asked name={name} asked={message} />
      <p className="chat-note">
        {message.failure ? `Not sent: ${message.failure.message}` : message.held ? "Not sent" : first ? "Sent once this answer is done" : "Waiting"}
        {message.held && <button type="button" className="tb canvas-control" onClick={onSend}>Send</button>}
        {onChange && <button type="button" className="iconb" aria-label="Change message" title="Change message" onClick={onChange}><Icon name="edit" /></button>}
        <button type="button" className="iconb" aria-label="Take message back" title="Take message back" onClick={onBack}><Icon name="close" /></button>
      </p>
    </li>
  )
}

export function Failed({ name, failure, children }: { name: string; failure: ErrorBody; children?: ReactNode }) {
  const said = formatRenderFailure(name, failure)
  return (
    <div className="chat-failed" role="alert">
      <p>{failure.message}</p>
      {said.remedy && <p className="muted">{said.remedy}</p>}
      {children}
    </div>
  )
}

/** What answer `turn` asked and nobody has answered, while the talk went on: each with its buttons, as long as that stands. */
export function OpenAsks({ name, view, turn, saying }: { name: string; view: NodeRecord; turn: Turn; saying?: string }) {
  return view.asset?.work?.map(({ answer, asks, open }) => open && asks && answer === turn.id && (
    <Asks key={asks.call} name={name} answer={answer} asks={asks} saying={saying === answer} changed={view.ui.asksAgain === asks.call} />
  ))
}

/** What goes on at the end of the talk `said`: the answer being written, or what its calls do. */
export function useTalk(name: string, view: NodeRecord, said: Turn[]) {
  const store = useCanvasStore()
  const [ending, setEnding] = useState<string>()
  const last = said.at(-1)
  const live = last?.live ? last : undefined
  // Between two of its answers, Calcifer does what the last one calls for, or waits for a word on what it asks (cl-1486).
  const work = view.asset?.work?.find((one) => !one.open && said.some((turn) => turn.id === one.answer))
  // Older messages summed up ahead of the next question, which needn't wait for that unless it wouldn't fit.
  const sum = view.asset?.sums?.find((one) => one.answer && one.answer !== live?.summing?.answer && said.some((turn) => turn.id === one.answer))
  const endWork = (answer: string) => {
    setEnding(answer)
    void store.stopWork(answer).finally(() => setEnding(undefined))
  }
  const writing = useWriting(view, live?.run)
  const now = streamedWords(writing)
  // Stopped, its run says nothing more; what it said stays until its version lands with it.
  const spoken = useRef<{ id?: string; words?: string }>({})
  if (spoken.current.id !== live?.id) spoken.current = { id: live?.id }
  if (now !== undefined) spoken.current.words = now
  const { thinking, warning, call } = useThinking(live?.id, live?.run)
  return {
    name,
    view,
    last,
    live,
    work,
    sum,
    ending,
    endWork,
    /** The answer a person has just said something to, until Calcifer has heard it: Stop takes that back. */
    saying: view.ui.saying,
    stopping: Boolean(live && suppressedTakesOf(view).has(live.id)),
    // Its last word is out: what's left is to keep it, and that takes as long as a disk does.
    written: Boolean(writing && (settled(writing) || writing.text?.some((item) => item.ended))),
    words: spoken.current.words,
    thinking,
    warning,
    /** The call it's writing just now, as far as that's known. */
    call,
  }
}
export type Talk = ReturnType<typeof useTalk>

/** Turn `index` of `said`, answered: what was thought, said, called for and done, and why it stops where it does. */
export function Answer({ talk, said, index, before, busy, onGoOn, children }: {
  talk: Talk
  said: Turn[]
  index: number
  /** The turn it goes on from. */
  before: Turn | undefined
  busy: boolean
  onGoOn(answer: string): void
  /** After what it called for of Cozy's own. */
  children?: ReactNode
}) {
  const store = useCanvasStore()
  const { name, view, last, live, work, sum, saying } = talk
  const turn = said[index]!
  const answer = turn === live ? talk.words : turn.answer
  const thought = turn === live ? talk.thinking : store.thoughtOf(turn.id)
  const own = turn.calls?.filter((call) => call.own) ?? []
  const working = work?.answer === turn.id ? work : undefined
  const goesOn = index + 1 < said.length && wentOn(said[index + 1]!)
  let question = index
  while (question > 0 && wentOn(said[question]!)) question--
  const goOn = (from: string) => (
    <button type="button" className="tb canvas-control" disabled={busy} onClick={() => onGoOn(from)}>{saying === from ? "Waiting…" : "Go on"}</button>
  )
  return (
    <div className="chat-answer">
      {thought && <Aside line={turn === live && !answer ? "Thinking…" : "Thoughts"} text={thought} live={turn === live && !answer} />}
      {answer && <Markdown text={answer} />}
      {own.length > 0 && <Did calls={own} working={Boolean(working && !working.asks)} />}
      {working?.asks && <Asks key={`${working.answer} ${working.asks.call}`} name={name} answer={working.answer} asks={working.asks} saying={saying === working.answer} changed={view.ui.asksAgain === working.asks.call} />}
      <OpenAsks name={name} view={view} turn={turn} saying={saying} />
      {children}
      {turn === live && !answer && !thought && (talk.stopping ? <p className="chat-note">Stopping…</p> : turn.waits ? <p className="chat-note">It's sent once a machine is up.</p> : turn.summing ? <SummingUp view={view} sum={turn.summing} shortOfRam={before?.shortOfRam} /> : turn.run === undefined ? <p className="chat-note">Waiting…</p> : <RunFace view={view} name={name} number={turn.run} whole above />)}
      {turn === live && talk.warning && <p className="chat-note" role="status">{talk.warning}</p>}
      {turn !== live && turn.number === undefined && !turn.failure && <p className="chat-note">This wasn't answered.</p>}
      {turn.absent && <p className="chat-note">This answer isn't on this computer.</p>}
      {turn.failure && <Failed name={name} failure={turn.failure} />}
      {turn.cut && <p className="chat-note">{CUT[turn.cut]}{turn.cut === "stopped" && !turn.ended && turn === last && !work && wentOn(turn) && goOn(turn.after!)}</p>}
      {sum?.answer === turn.id && (
        <SummingUp view={view} sum={sum} shortOfRam={turn.shortOfRam}>
          <button type="button" className="tb canvas-control" title="Stop summing up" disabled={talk.ending === turn.id} onClick={() => talk.endWork(turn.id)}><Icon name="stop" />Stop</button>
        </SummingUp>
      )}
      {turn === last && turn.unsummed && <p className="chat-note">Cozy couldn't sum up the older messages: {turn.unsummed}. It tries again when the conversation is longer.</p>}
      {turn === last && turn.slow && !sum && <p className="chat-note">This conversation is long for this GPU, so answers can be slow.</p>}
      {!goesOn && !working && turn !== live && <Changed question={said[question]!.id} />}
      {turn.ended && !goesOn && <p className="chat-note">{turn.ended}{turn === last && !work && goOn(turn.id)}</p>}
    </div>
  )
}

/** A log that stays at its end as more is said, until its person scrolls up. `said`: all that's shown in it. */
export function useAtEnd(said: readonly unknown[]) {
  const list = useRef<HTMLDivElement>(null)
  const atEnd = useRef(true)
  const top = useRef(0)
  // The turn to bring into view, its answer changed for another.
  const look = useRef<string | undefined>(undefined)
  useLayoutEffect(() => {
    const held = list.current
    if (look.current !== undefined) held?.querySelector(`[data-turn="${look.current}"]`)?.scrollIntoView({ block: "nearest" })
    else if (held && atEnd.current) held.scrollTop = held.scrollHeight
    look.current = undefined
  }, said)
  // Made lower, by its frame or by the field under it growing, it still ends at its end.
  useEffect(() => {
    const held = list.current
    if (!held) return
    const watch = new ResizeObserver(() => { if (atEnd.current) held.scrollTop = held.scrollHeight })
    watch.observe(held)
    return () => watch.disconnect()
  }, [])
  const onScroll = () => {
    const held = list.current
    if (!held) return
    const left = held.scrollHeight - held.scrollTop - held.clientHeight
    if (held.scrollTop < top.current && left > 1) atEnd.current = false
    else if (left < 32) atEnd.current = true
    top.current = held.scrollTop
  }
  return { list, atEnd, look, onScroll }
}

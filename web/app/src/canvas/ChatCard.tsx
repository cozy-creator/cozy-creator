import { type ClipboardEvent, type ReactNode, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react"
import { useConnection } from "../app/Connection"
import type { Called, ErrorBody, MessageNow, Question, Returned, RunEvent, SummaryNow, SumNow, ToolField } from "../api/calcifer"
import { holdThinking } from "../api/events"
import { plain } from "../panels/common"
import { follow } from "../panels/follow"
import { settled } from "../panels/runs/words"
import { CopyButton } from "../ui/Copyable"
import { formatRenderFailure } from "../ui/errorCopy"
import { Icon } from "../ui/Icon"
import { Markdown } from "../ui/Markdown"
import { useSignal } from "../ui/signal"
import { AssetEdit } from "./AssetEdit"
import { selectionOffsets } from "./caret"
import { answered, beside, branch, type ChatUi, endOf, heardOf, lineOf, moving, newestFrom, type Turn, turnsOf, wentOn } from "./chat"
import { Asks, Changed, Did, DirectorBar } from "./ChatWork"
import { useCanvasStore } from "./context"
import { Thumb, useWords, useWriting } from "./Media"
import { MentionText } from "./MentionText"
import { type Coming, pastedAfter, type Pasted, pastedIn, pastedOf } from "./pasted"
import { RunFace } from "./RunFace"
import { streamedWords } from "./streamed"
import { type NodeRecord, suppressedTakesOf } from "./state"
import { chipWords, withMentions } from "./text"
import { ToolLine } from "./ToolLine"
import "./ChatCard.css"

/** What a copy made in a chat's composer carries besides its words. A page can only learn it once those words are pasted there, so both count. */
const COPIED = "application/x-cozy-words"
/** The last such copy: its words, and what of them was pasted. */
let copied: { id: string; words: string; parts: Pasted } | undefined
/** Words as a clipboard may give them back: Windows ends lines its own way. */
const clip = (words: string) => words.replace(/\r\n?/g, "\n").trimEnd()

const CUT: Record<string, string> = {
  stopped: "You stopped this answer here.",
  length: "This answer reached its length limit. You can raise the limit in Settings, or ask it to go on.",
  capacity: "This answer stops here because the conversation is as long as the model can read. Ask it to go on, and it sums up the older messages first.",
  memory: "The GPU ran out of memory here. Ask it to go on, or first close what else uses the GPU.",
}

/** What turn `id`'s run thinks before it answers, as it comes, and what it last warned of, such as why it's slow. Heard to the run's
 *  end: its answer comes on another stream, which can be ahead. */
function useThinking(id: string | undefined, run: number | undefined): { thinking?: string; warning?: string } {
  const { client } = useConnection()
  const store = useCanvasStore()
  const project = store.projectId
  const [, heard] = useState(0)
  const [warned, setWarned] = useState<{ id: string; warning: string }>()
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
  return { thinking: id && store.thoughtOf(id), warning: warned?.id === id ? warned?.warning : undefined }
}

/** `words` laid out as JSON when they are, else as they are. */
function laidOut(words: string): string {
  try { return JSON.stringify(JSON.parse(words), null, 2) } catch { return words }
}

/** What the functions `calls` names returned, as the model was told. */
function Returns({ calls, returned }: { calls: readonly Called[] | undefined; returned: readonly Returned[] }) {
  return returned.map((one) => (
    <div key={one.call} className="chat-call" data-returned>
      <p><code>{calls?.find((call) => call.id === one.call)?.name ?? "A function"}</code> returned</p>
      <pre>{laidOut(one.output)}</pre>
    </div>
  ))
}

/** The functions an answer calls that its app does. With `onReturn`, what each returned can be written. */
function Calls({ calls, onReturn }: { calls: readonly Called[]; onReturn?: (returned: Returned[]) => void }) {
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

/** What was asked: its words, each mention a chip, and the files it mentions as they were sent. */
function Asked({ name, asked }: { name: string; asked: Pick<Question, "text" | "files" | "cut"> }) {
  const toolFields = useCanvasStore().toolFieldsOf(name)
  return (
    <div className="chat-asked">
      {asked.files?.length ? (
        <div className="chat-files">
          {asked.files.map((sha256, at) => <Thumb key={`${sha256}:${at}`} sha256={sha256} cardWidth={160} exact />)}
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
function Summary({ text, unseen = [], shortOfRam }: SummaryNow & { shortOfRam?: boolean }) {
  const files = unseen.length === 1 ? `one ${unseen[0]!.kind}` : unseen.every((file) => file.kind === unseen[0]!.kind) ? `${unseen.length} ${unseen[0]?.kind}s` : `${unseen.length} files`
  const line = `From here the model reads a summary of the older messages${unseen.length ? `, and no longer sees ${files}` : ""}${shortOfRam ? ", as there was too little free RAM for a longer conversation" : ""}`
  return (
    <Aside line={line} text={text} summary>
      {unseen.length > 0 && (
        <ul className="chat-unseen" aria-label="What the model no longer sees">
          {unseen.map((file) => <li key={file.sha256}><Thumb sha256={file.sha256} cardWidth={72} exact />{file.name}</li>)}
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
function Waits({ name, message, first, onSend, onChange, onBack }: { name: string; message: MessageNow; first: boolean; onSend(): void; onChange(): void; onBack(): void }) {
  return (
    <li data-message={message.take} data-held={message.held || undefined}>
      <Asked name={name} asked={message} />
      <p className="chat-note">
        {message.failure ? `Not sent: ${message.failure.message}` : message.held ? "Not sent" : first ? "Sent once this answer is done" : "Waiting"}
        {message.held && <button type="button" className="tb canvas-control" onClick={onSend}>Send</button>}
        <button type="button" className="iconb" aria-label="Change message" title="Change message" onClick={onChange}><Icon name="edit" /></button>
        <button type="button" className="iconb" aria-label="Take message back" title="Take message back" onClick={onBack}><Icon name="close" /></button>
      </p>
    </li>
  )
}

function Failed({ name, failure }: { name: string; failure: ErrorBody }) {
  const said = formatRenderFailure(name, failure)
  return (
    <div className="chat-failed" role="alert">
      <p>{failure.message}</p>
      {said.remedy && <p className="muted">{said.remedy}</p>}
    </div>
  )
}

/** A chat in Focus (cl-1462): the conversation, and under it what's said next. */
export function ChatCard({ name, view, field, status }: { name: string; view: NodeRecord; field: ToolField; status: ReactNode }) {
  const store = useCanvasStore()
  const entering = useSignal(store.focusEntering)
  const [settings, setSettings] = useState(false)
  const element = useRef<HTMLDivElement>(null)
  const list = useRef<HTMLDivElement>(null)
  const atEnd = useRef(true)
  const top = useRef(0)
  // The turn to bring into view, its answer changed for another.
  const look = useRef<string | undefined>(undefined)
  // Counts what's done here: a long question being read whole to edit is let go once something else is.
  const doing = useRef(0)
  useEffect(() => () => void doing.current++, [name])

  const chat = view.ui.chat
  const editing = chat?.editing
  const turns = useMemo(() => turnsOf(view), [view])
  const end = endOf(turns, chat)
  const { turns: said, cut } = useMemo(() => branch(turns, end), [turns, end])
  const line = useMemo(() => lineOf(view, turns, said), [view, turns, said])
  const last = said.at(-1)
  const live = last?.live ? last : undefined
  const stopping = Boolean(live && suppressedTakesOf(view).has(live.id))
  // Between two of its answers, Calcifer does what the last one calls for, or waits for a word on what it asks (cl-1486).
  const work = view.asset?.work?.find((one) => said.some((turn) => turn.id === one.answer))
  // Older messages summed up ahead of the next question, which needn't wait for that unless it wouldn't fit.
  const sum = view.asset?.sums?.find((one) => one.answer && one.answer !== live?.summing?.answer && said.some((turn) => turn.id === one.answer))
  const [ending, setEnding] = useState<string>()
  const endWork = (answer: string) => {
    setEnding(answer)
    void store.stopWork(answer).finally(() => setEnding(undefined))
  }

  const writing = useWriting(view, live?.run)
  // Its last word is out: what's left is to keep it, and that takes as long as a disk does.
  const written = Boolean(writing && (settled(writing) || writing.text?.some((item) => item.ended)))
  const now = streamedWords(writing)
  // Stopped, its run says nothing more; what it said stays until its version lands with it.
  const spoken = useRef<{ id?: string; words?: string }>({})
  if (spoken.current.id !== live?.id) spoken.current = { id: live?.id }
  if (now !== undefined) spoken.current.words = now
  const words = spoken.current.words
  const { thinking, warning } = useThinking(live?.id, live?.run)

  // What has landed is its version's from here.
  useEffect(() => {
    const heard = chat && heardOf(view, chat)
    if (heard !== chat) store.patchUi(name, { chat: heard })
  }, [store, name, chat, view])
  // Sent while it was being changed, what's typed is a message of its own.
  const changing = editing?.message
  const gone = changing !== undefined && !line.some((message) => message.take === changing)
  useEffect(() => {
    if (gone) store.patchUi(name, { chat: { ...store.get(name)?.ui.chat, editing: undefined } })
  }, [store, name, gone])

  const inComposer = () => {
    const value = store.valueOf(name, field.field)
    return typeof value === "string" ? value : ""
  }
  const typed = inComposer()
  // What a person let it do waits for the files being saved: Stop takes it back.
  const saying = view.ui.saying
  const busy = Boolean(live || (work ? !work.asks || saying === work.answer || !typed.trim() : saying))
  // What's said now goes on once all that is done: an answer, what it calls for, a yes on its way, and what's in line already.
  const inLine = moving(line)
  const behind = inLine.at(-1)?.take ?? live?.id ?? (work && !work.asks ? work.answer : undefined) ?? saying
  const ready = Boolean(typed.trim()) && !(editing?.turn && busy)
  const stops = busy && !(live && written)

  const focusComposer = () => element.current?.querySelector<HTMLElement>(".chat-composer [contenteditable]")?.focus({ preventScroll: true })
  // Hidden while it enters, it can't take the caret: once shown, it does.
  useEffect(() => { if (!entering) focusComposer() }, [entering, name])
  useLayoutEffect(() => {
    const held = list.current
    if (look.current !== undefined) held?.querySelector(`[data-turn="${look.current}"]`)?.scrollIntoView({ block: "nearest" })
    else if (held && atEnd.current) held.scrollTop = held.scrollHeight
    look.current = undefined
  }, [said, words, thinking, status, work, sum, line])

  // What was pasted is told by where it came from (cl-1745), never by comparing words: whatever a paste or a drop brings, but for what was cut,
  // copied or dragged in here, which is what it was.
  const pastedNow = () => store.get(name)?.ui.chat?.pasted ?? []
  const coming = useRef<(Coming & { drops?: boolean }) | undefined>(undefined)
  const dragged = useRef<Pasted | undefined>(undefined)
  const selected = () => {
    const held = element.current?.querySelector<HTMLElement>(".chat-composer [contenteditable]")
    const at = held && selectionOffsets(held)
    return at && ([Math.min(at.anchor, at.focus), Math.max(at.anchor, at.focus)] as const)
  }
  const taken = () => {
    const at = selected()
    return at && at[0] < at[1] ? { words: inComposer().slice(...at), parts: pastedIn(pastedNow(), ...at) } : undefined
  }
  const copies = (event: ClipboardEvent) => {
    const what = taken()
    if (!what) return
    copied = { id: crypto.randomUUID(), ...what }
    event.clipboardData.setData(COPIED, copied.id)
  }
  const pastes = (event: ClipboardEvent) => {
    const at = selected()
    const own = copied && event.clipboardData.getData(COPIED) === copied.id && clip(event.clipboardData.getData("text/plain")) === clip(copied.words)
    if (at) coming.current = { at: at[0], cut: at[1] - at[0], parts: own ? copied?.parts : undefined }
  }
  const comes = (was: string, text: string): Coming | undefined => {
    const next = coming.current
    if (!next?.drops) return next
    // What's dragged from here goes from there first. Once dropped, it's what is selected.
    const at = selected()
    if (text.length <= was.length) return undefined
    return { at: at && at[1] - at[0] === text.length - was.length ? at[0] : undefined, cut: 0, parts: next.parts }
  }
  // Words that are dropped say so just before they're put in. A file or a box dropped here never does: the canvas takes those.
  const write = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const held = write.current
    const drops = (event: InputEvent) => {
      if (event.inputType === "insertFromDrop") coming.current = { cut: 0, parts: dragged.current, drops: true }
    }
    held?.addEventListener("beforeinput", drops, true)
    return () => held?.removeEventListener("beforeinput", drops, true)
  }, [])
  const compose = (text: string, pasted?: Pasted) => {
    const was = inComposer()
    const parts = pasted ?? pastedAfter(pastedNow(), was, text, comes(was, text))
    store.setDraft(name, field.field, text)
    const now = store.get(name)?.ui.chat
    if (parts.length || now?.pasted?.length) store.patchUi(name, { chat: { ...now, pasted: parts } })
  }
  /** The turn that what's said next goes on from. */
  const from = last && !answered(last) ? turns.find((turn) => turn.id === last.after) : last
  const send = () => {
    if (!ready) return
    doing.current++
    atEnd.current = true
    const instead = turns.find((turn) => turn.id === editing?.turn)
    const pasted = chat?.pasted ?? []
    compose(editing?.typed ?? "", editing?.pasted ?? [])
    if (editing) store.patchUi(name, { chat: { ...chat, editing: undefined, pasted: editing.pasted } })
    if (editing?.message) store.changeMessage(name, editing.message, { text: typed, pasted })
    else if (instead) void store.askAgain(name, instead, typed, pasted)
    else if (behind) store.lineUp(name, typed, behind, pasted)
    else store.ask(name, typed, from, undefined, undefined, pasted)
    focusComposer()
  }
  const show = (change: ChatUi) => {
    doing.current++
    if (editing) compose(editing.typed, editing.pasted ?? [])
    store.patchUi(name, { chat: { sent: chat?.sent, line: chat?.line, back: chat?.back, pasted: editing ? editing.pasted : chat?.pasted, ...change } })
  }
  /** Puts the `words` of `what` into the composer to be changed. What was being typed there comes back after. */
  const composeInstead = (words: string, what: { turn?: string; message?: string }, pasted: Pasted) => {
    const now = store.get(name)?.ui.chat
    const was = now?.editing ?? { typed: inComposer(), pasted: now?.pasted }
    store.patchUi(name, { chat: { ...now, editing: { ...what, typed: was.typed, pasted: was.pasted } } })
    compose(words, pasted)
    focusComposer()
  }
  const edit = async (turn: Turn) => {
    const mine = ++doing.current
    const words = turn.asked?.cut ? await store.wordsOf(name, turn) : turn.asked?.text
    if (words === undefined || doing.current !== mine) return
    composeInstead(words, { turn: turn.id }, pastedOf({ text: words, pasted: turn.asked?.pasted }))
  }
  const change = async (message: MessageNow) => {
    const mine = ++doing.current
    const whole = await store.messageOf(name, message)
    if (whole === undefined || doing.current !== mine) return
    composeInstead(whole.text, { message: message.take }, pastedOf(whole))
  }
  /** Lets it go on from `answer`, where its work stopped. */
  const goOn = (answer: string) => (
    <button type="button" className="tb canvas-control" disabled={busy} onClick={() => {
      doing.current++
      atEnd.current = true
      void store.sayToChat(name, { say: "go_on", answer, on: [] })
    }}>{saying === answer ? "Waiting…" : "Go on"}</button>
  )
  const leaveEdit = () => {
    doing.current++
    if (editing) compose(editing.typed, editing.pasted ?? [])
    store.patchUi(name, { chat: { ...chat, editing: undefined, pasted: editing?.pasted } })
    focusComposer()
  }

  return (
    <div
      className="chat"
      ref={element}
      onKeyDown={(event) => {
        if (event.key !== "Escape" || !editing || event.isDefaultPrevented()) return
        event.preventDefault()
        leaveEdit()
      }}
    >
      <div className="chat-bar">
        <ToolLine name={name} view={view} width={640} />
        <button type="button" className="tb canvas-control" aria-expanded={settings} onClick={() => setSettings((was) => !was)}>Settings</button>
        <button type="button" className="tb canvas-control" disabled={!said.length} onClick={() => {
          show({ fresh: true })
          focusComposer()
        }}><Icon name="plus" />New conversation</button>
      </div>
      {settings && <div className="chat-settings canvas-control"><AssetEdit name={name} view={view} editing asked={field} /></div>}
      <div
        className="chat-said"
        ref={list}
        role="log"
        aria-label="Conversation"
        tabIndex={0}
        onScroll={(event) => {
          const held = event.currentTarget
          const left = held.scrollHeight - held.scrollTop - held.clientHeight
          if (held.scrollTop < top.current && left > 1) atEnd.current = false
          else if (left < 32) atEnd.current = true
          top.current = held.scrollTop
        }}
      >
        {!said.length && <p className="chat-empty">Ask anything. Type &lt; to mention a picture or video from the canvas.</p>}
        {!said.length && turns.length > 0 && <button type="button" className="tb canvas-control" onClick={() => show({})}><Icon name="back" />Back to the last conversation</button>}
        {cut && <p className="chat-note">Earlier messages were deleted, so the model doesn't see them.</p>}
        {said.map((turn, index) => {
          const among = beside(turns, turn)
          const at = among.findIndex((other) => other.id === turn.id)
          const what = turn.after === undefined ? "Conversation" : "Answer"
          const go = (other: Turn) => {
            look.current = other.id
            show({ end: newestFrom(turns, other.id) })
          }
          const answer = turn === live ? words : turn.answer
          const thought = turn === live ? thinking : store.thoughtOf(turn.id)
          const own = turn.calls?.filter((call) => call.own) ?? []
          const before = turns.find((other) => other.id === turn.after)
          const theirs = turn.calls?.filter((call) => !call.own) ?? []
          const working = work?.answer === turn.id ? work : undefined
          let question = index
          while (question > 0 && wentOn(said[question]!)) question--
          const goesOn = index + 1 < said.length && wentOn(said[index + 1]!)
          return (
            <article key={turn.id} className="chat-turn" data-turn={turn.id} data-version={turn.number} data-went-on={wentOn(turn) || undefined} data-writing={turn === live || undefined}>
              {turn.summary && <Summary {...turn.summary} shortOfRam={before?.shortOfRam} />}
              {turn.asked?.returned?.length ? <Returns calls={before?.calls} returned={turn.asked.returned} /> : null}
              {turn.asked && (turn.asked.text.trim() || turn.asked.files?.length) ? <Asked name={name} asked={turn.asked} /> : null}
              <div className="chat-answer">
                {thought && <Aside line={turn === live && !answer ? "Thinking…" : "Thoughts"} text={thought} live={turn === live && !answer} />}
                {answer && <Markdown text={answer} />}
                {own.length > 0 && <Did calls={own} working={Boolean(working && !working.asks)} />}
                {working?.director && <DirectorBar name={name} answer={working.answer} director={working.director} saying={saying === working.answer} />}
                {working?.asks && <Asks key={`${working.answer} ${working.asks.call}`} name={name} answer={working.answer} asks={working.asks} saying={saying === working.answer} changed={view.ui.asksAgain === working.asks.call} />}
                {theirs.length > 0 && <Calls calls={theirs} onReturn={turn === last && answered(turn) && !work ? (returned) => {
                  doing.current++
                  atEnd.current = true
                  if (editing) leaveEdit()
                  store.ask(name, "", turn, undefined, returned)
                } : undefined} />}
                {turn === live && !answer && !thought && (stopping ? <p className="chat-note">Stopping…</p> : turn.waits ? <p className="chat-note">It's sent once a machine is up.</p> : turn.summing ? <SummingUp view={view} sum={turn.summing} shortOfRam={before?.shortOfRam} /> : turn.run === undefined ? <p className="chat-note">Waiting…</p> : <RunFace view={view} name={name} number={turn.run} whole above />)}
                {turn === live && warning && <p className="chat-note" role="status">{warning}</p>}
                {turn !== live && turn.number === undefined && !turn.failure && <p className="chat-note">This wasn't answered.</p>}
                {turn.absent && <p className="chat-note">This answer isn't on this computer.</p>}
                {turn.failure && <Failed name={name} failure={turn.failure} />}
                {turn.cut && <p className="chat-note">{CUT[turn.cut]}{turn.cut === "stopped" && !turn.ended && turn === last && !work && wentOn(turn) && goOn(turn.after!)}</p>}
                {sum?.answer === turn.id && (
                  <SummingUp view={view} sum={sum} shortOfRam={turn.shortOfRam}>
                    <button type="button" className="tb canvas-control" title="Stop summing up" disabled={ending === turn.id} onClick={() => endWork(turn.id)}><Icon name="stop" />Stop</button>
                  </SummingUp>
                )}
                {turn === last && turn.unsummed && <p className="chat-note">Cozy couldn't sum up the older messages: {turn.unsummed}. It tries again when the conversation is longer.</p>}
                {turn === last && turn.slow && !sum && <p className="chat-note">This conversation is long for this GPU, so answers can be slow.</p>}
                {!goesOn && !working && turn !== live && <Changed question={said[question]!.id} />}
                {turn.ended && !goesOn && <p className="chat-note">{turn.ended}{turn === last && !work && goOn(turn.id)}</p>}
              </div>
              {turn !== live && (among.length > 1 || (turn === last ? !work : !goesOn)) && (
                <div className="chat-actions">
                  {among.length > 1 && (
                    <span className="chat-beside" role="group" aria-label={`${what} ${at + 1} of ${among.length}`}>
                      <button type="button" className="iconb" aria-label={`Previous ${what.toLowerCase()}`} disabled={at === 0} onClick={() => go(among[at - 1])}><Icon name="back" /></button>
                      {at + 1} / {among.length}
                      <button type="button" className="iconb" aria-label={`Next ${what.toLowerCase()}`} disabled={at === among.length - 1} onClick={() => go(among[at + 1])}><Icon name="forward" /></button>
                    </span>
                  )}
                  {turn.answer && <CopyButton text={turn.answer} title="Copy answer" />}
                  {turn.asked && (
                    <>
                      {said[question]!.asked?.text.trim() && <button type="button" className="iconb" aria-label="Edit question" title="Edit question" disabled={busy} onClick={() => void edit(said[question]!)}><Icon name="edit" /></button>}
                      <button type="button" className="iconb" aria-label="Answer again" title="Answer again" disabled={busy} onClick={() => {
                        doing.current++
                        if (editing) leaveEdit()
                        atEnd.current = true
                        if (wentOn(turn)) void store.sayToChat(name, { say: "go_on", answer: turn.after!, on: [] })
                        else void store.askAgain(name, turn)
                      }}><Icon name="redo" /></button>
                    </>
                  )}
                </div>
              )}
            </article>
          )
        })}
        {line.length > 0 && (
          <ul className="chat-line" aria-label="Messages in line">
            {line.map((message) => (
              <Waits
                key={message.take}
                name={name}
                message={message}
                first={message === inLine[0]}
                onSend={() => {
                  doing.current++
                  atEnd.current = true
                  store.changeMessage(name, message.take, { send: { after: message.after ? (behind ?? from?.id) : undefined } })
                }}
                onChange={() => void change(message)}
                onBack={() => {
                  if (changing === message.take) leaveEdit()
                  void store.unline(name, message.take)
                }}
              />
            ))}
          </ul>
        )}
      </div>
      {status}
      <div className="chat-composer canvas-control">
        {editing && (
          <p className="chat-editing">
            {editing.message ? "Changing a message that isn't sent yet." : "Editing a question. Its answer appears beside the first one."}
            <button type="button" className="tb" onClick={leaveEdit}>Cancel</button>
          </p>
        )}
        <div
          ref={write}
          className="chat-write"
          onCopyCapture={copies}
          onCutCapture={copies}
          onPasteCapture={pastes}
          onPaste={() => void (coming.current = undefined)}
          onDragStartCapture={() => void (dragged.current = taken()?.parts)}
          onDragEndCapture={() => void (dragged.current = undefined)}
          onInput={(event) => {
            if ((event.nativeEvent as InputEvent).inputType === "insertFromDrop") coming.current = undefined
          }}
        >
          <MentionText
            asset={name}
            place={field.field}
            field={field}
            value={typed}
            label="Message"
            placeholder={said.length ? "Reply" : "Message"}
            missing={view.asset?.missing ?? []}
            enterSubmits
            pasted={pastedNow}
            onDraft={compose}
            onSave={() => void store.save(name)}
            onSubmit={send}
          />
          {(!stops || ready) && <button type="button" className="run chat-send" aria-label="Send" title={behind ? "Send once this is done (Enter)" : "Send (Enter)"} disabled={!ready} onClick={send}><Icon name="play" />Send</button>}
          {stops && (
            <button type="button" className="run chat-send" aria-label="Stop" title="Stop" disabled={live ? stopping : ending === (work?.answer ?? saying)} onClick={() => {
                if (live) return store.stopAsking(name, live)
                endWork(work?.answer ?? saying!)
              }}><Icon name="stop" />Stop</button>
          )}
        </div>
      </div>
    </div>
  )
}

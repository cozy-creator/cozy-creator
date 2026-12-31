import { useQuery, useQueryClient } from "@tanstack/react-query"
import { Fragment, useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react"
import { machinesQuery } from "../api/queries"
import { useConnection } from "../app/Connection"
import { useAssistantSetting } from "../panels/common"
import { percentOf } from "../panels/format"
import { called } from "../panels/machines/words"
import { Icon } from "../ui/Icon"
import { Markdown } from "../ui/Markdown"
import { useSignal } from "../ui/signal"
import { type AssistantNow, assistantQuery, boxesOf, lookingAt, shownFor, whatItDid } from "./assistant"
import { useNodesValue } from "./board/context"
import { LET_GO, type LetGo } from "./carry"
import { branch, endOf, lineOf, moving, type Turn, turnsOf, wentOn } from "./chat"
import { Asks } from "./ChatWork"
import { useCanvasStore, useElement } from "./context"
import { type LookedAt, lookedAt } from "./lookedAt"
import { isGone, MadeCard } from "./MadeCard"
import { MentionText } from "./MentionText"
import { type NodeRecord, QUIET_RENDER } from "./state"
import { Asked, CUT, Failed, type Talk, useAtEnd, useTalk, Waits } from "./Talk"
import { NOT_RESPONDING, useTakeNow } from "./TakeProgress"
import { usePastedRanges } from "./usePastedRanges"
import "./AssistantTalk.css"

/** Its row before somebody has written to it. */
const NOBODY = { id: "assistant", localName: "", render: QUIET_RENDER, ui: {}, overlay: { kind: "idle" }, pose: { kind: "synced", card: { x: 0, y: 0 } } } as unknown as NodeRecord

/** The assistant's row, empty until somebody has written to it. */
export function useAssistant(): { name: string; view: NodeRecord } {
  const name = useSignal(useCanvasStore().assistantName)
  return { name, view: useElement(name) ?? NOBODY }
}

/** What `read` says of boxes `names`, again whenever one of them changes. */
function useOf<T extends string | boolean>(names: readonly string[], read: () => T): T {
  const store = useCanvasStore()
  const all = names.join("\n")
  const subscribe = useCallback((listener: () => void) => {
    const stops = all.split("\n").map((name) => store.subscribe(name, listener))
    return () => { for (const stop of stops) stop() }
  }, [store, all])
  return useSyncExternalStore(subscribe, read)
}

/** What its person has before them, until they take it off; what they look at next is told again. */
function useLookedAt(): { looked: LookedAt | null; takeOff(): void } {
  const store = useCanvasStore()
  const focused = useSignal(store.focusedName)
  const selected = useNodesValue((nodes) => nodes.filter((node) => node.selected && node.type === "element").map((node) => node.data.name).join("\n"))
  const names = useMemo(() => (focused ? [focused] : selected ? selected.split("\n") : []), [focused, selected])
  const said = useOf(names, () => JSON.stringify(lookedAt(store, focused, names)))
  const [off, setOff] = useState<string>()
  useEffect(() => { if (off !== said) setOff(undefined) }, [off, said])
  const looked = useMemo(() => JSON.parse(said) as LookedAt | null, [said])
  return { looked: off === said ? null : looked, takeOff: () => setOff(said) }
}

/** Whether it has been so for a second: with its model loaded, each answer passes through these steps in no time. */
function useLasts(so: boolean): boolean {
  const [lasts, setLasts] = useState(false)
  useEffect(() => {
    if (!so) return setLasts(false)
    const later = setTimeout(() => setLasts(true), 1000)
    return () => clearTimeout(later)
  }, [so])
  return so && lasts
}

/** One quiet line, as long as it's at work and nothing else shows that: what it looks up, or what it waits for. */
function AtWork({ talk, said }: { talk: Talk; said: Turn[] }) {
  const { live, work, sum, view } = talk
  const { machine, now: { phase, share } } = useTakeNow(view, live?.run)
  const { client } = useConnection()
  const { data: who } = useQuery(assistantQuery(client, useCanvasStore().projectId!))
  const before = said.at(live ? -2 : -1)?.calls?.filter((call) => call.own)
  const now = before?.find((call) => !call.did) ?? before?.at(-1)
  // Sent, and its machine has ended: back in line.
  const homeless = live && (live.waits || (live.run === undefined && view.ui.noMachine))
  const gettingReady = useLasts(Boolean(live) && live?.run !== undefined && !["Starting", "Rendering", "Saving"].includes(phase))
  const words = talk.stopping ? "Stopping…"
    : homeless ? (who?.cannot ? undefined : "It's sent once a machine is up.") // Else the talk's end says why.
    : live?.summing || sum ? "Going back over what was said…"
    : live && machine && phase === NOT_RESPONDING ? `${called(machine)} isn't responding…`
    : gettingReady ? `${phase}${who?.title && ["Loading", "Downloading"].includes(phase) ? ` ${who.title}` : ""}…${share === undefined ? "" : ` ${percentOf(share)}%`}`
    : lookingAt(now) ?? (live ? "Thinking…" : undefined)
  const waits = live ? !talk.words : work ? !work.asks : false
  return waits && words ? <p className="chat-note assistant-at-work" role="status">{words}</p> : null
}

/** Takes back all that the assistant did for message `question`, as one step: seen on the message under the pointer or by keys, and as long as
 *  it's undone. */
function UndoMessage({ question }: { question: string }) {
  const store = useCanvasStore()
  const { history } = store
  useSignal(history.moved)
  useSignal(history.entries)
  const edit = `chat:${question}`
  const step = history.entryOf(edit)
  const missing = !step
  useEffect(() => { if (missing) history.ensureObserved(edit) }, [history, edit, missing])
  if (!step) return null
  const { words, undone, except } = step
  const kept = except.length ? ` Except ${new Intl.ListFormat("en").format(except)}, which changed since.` : ""
  return (
    <button type="button" className="assistant-undo" data-undone={undone || undefined} title={`${undone ? "Undone" : "Undo"}: ${words}.${kept}`} onClick={() => (undone ? store.redo({ edit }) : store.undo({ edit }))}>
      <Icon name={undone ? "redo" : "undo"} />
      {undone ? "Redo" : "Undo"}
    </button>
  )
}

/** A message and all that came of it: words, and a card for each thing that was made. */
function Said({ turns, talk, name, busy, onGoOn }: { turns: Turn[]; talk: Talk; name: string; busy: boolean; onGoOn(answer: string): void }) {
  const store = useCanvasStore()
  useSignal(store.names)
  const [first] = turns
  const calls = turns.flatMap((turn) => turn.calls?.filter((call) => call.own) ?? [])
  const { live, work, last, saying, view } = talk
  const goesOn = turns.some((turn) => turn === live || work?.answer === turn.id)
  const shown = shownFor(calls)
  const did = whatItDid(calls)
  // A render that's under way hasn't said yet what it makes: its boxes show it.
  const rendering = goesOn && work && !work.asks ? calls.filter((call) => !call.did && call.name === "render").flatMap(boxesOf) : []
  const told = new Set([...shown.values()].flat().map((card) => card.box))
  const under = rendering.flatMap((box) => {
    const id = store.get(box)?.asset?.id
    return id && !told.has(id) ? [{ box: id, name: box }] : []
  })
  const ended = turns.some((turn) => turn.ended)
  // Its card says that it was stopped, and offers it again.
  const taken = ended ? [...shown.values()].flat().flatMap(({ box, take }) => (take === undefined ? [] : [{ take, of: store.nameOfBox(box) ?? "" }])) : []
  const stopped = useOf(taken.map(({ of }) => of), () => taken.some(({ take, of }) => {
    const held = store.get(of)
    return Boolean(held) && isGone(held!, take, store.draftStateOf(of).drafts)
  }))
  const goOn = (from: string) => <button type="button" className="tb canvas-control" disabled={busy} onClick={() => onGoOn(from)}>{saying === from ? "Waiting…" : "Go on"}</button>
  return (
    <section className="chat-turn" data-turn={first!.id} data-writing={goesOn || undefined}>
      {first!.asked && (first!.asked.text.trim() || first!.asked.files?.length) ? <Asked name={name} asked={first!.asked} /> : null}
      <div className="chat-answer">
        {turns.map((turn) => {
          const words = turn === live ? talk.words : turn.answer
          const asks = work?.answer === turn.id ? work.asks : undefined
          return (
            <Fragment key={turn.id}>
              {words && <Markdown text={words} />}
              {turn.calls?.flatMap((call) => shown.get(call) ?? []).map((card) => <MadeCard key={`${card.box} ${card.take}`} {...card} ended={ended} />)}
              {asks && <Asks key={`${turn.id} ${asks.call}`} name={name} answer={turn.id} asks={asks} saying={saying === turn.id} changed={view.ui.asksAgain === asks.call} />}
              {turn !== live && turn.number === undefined && !turn.failure && <p className="chat-note">This wasn't answered.</p>}
              {turn.absent && <p className="chat-note">This answer isn't on this computer.</p>}
              {turn.failure && <Failed name={name} failure={turn.failure} />}
              {turn.cut && <p className="chat-note">{CUT[turn.cut]}{turn.cut === "stopped" && !turn.ended && turn === last && !work && wentOn(turn) && goOn(turn.after!)}</p>}
              {turn.ended && turn === turns.at(-1) && !stopped && <p className="chat-note">{turn.ended}{turn === last && !work && goOn(turn.id)}</p>}
            </Fragment>
          )
        })}
        {under.map((card) => <MadeCard key={card.box} {...card} />)}
        {!goesOn && did.length > 0 && <ul className="chat-note assistant-did" aria-label="What was done">{did.map((line) => <li key={line}>{line}</li>)}</ul>}
        {turns.at(-1) === last && !rendering.length && <AtWork talk={talk} said={turns} />}
      </div>
      {!goesOn && <UndoMessage question={first!.id} />}
    </section>
  )
}

/** What's said next, with what's before its person's eyes. Apart from the talk above it: a letter typed draws none of that again. */
function Foot({ now, talk, field, onSend }: { now: AssistantNow | undefined; talk: Talk; field(): HTMLElement | null | undefined; onSend(): void }) {
  const store = useCanvasStore()
  const { text } = useSignal(store.toAssistant)
  const { looked, takeOff } = useLookedAt()
  const { name, live, work, saying } = talk
  const waits = Boolean(work?.asks) && saying !== work?.answer
  const busy = Boolean(live || work || saying)
  const stops = busy && !waits && !(live && talk.written)
  // With no machine up, it waits till one is.
  const ready = Boolean(text.trim()) && (!now?.cannot || now.cannot.code === "no_machine")
  const { containerProps, onDraft } = usePastedRanges({
    getText: () => store.toAssistant.get().text,
    getPasted: () => store.toAssistant.get().pasted,
    onChange: (text, pasted) => store.toAssistant.set({ text, pasted }),
  })
  const send = () => {
    if (!ready) return
    onSend()
    store.tellAssistant(looked?.at)
    field()?.focus({ preventScroll: true })
  }
  return (
    <div className="assistant-foot">
      {looked && (
        <p className="assistant-looked">
          {looked.icon && <Icon name={looked.icon} />}
          <span>{looked.words}</span>
          <button type="button" aria-label={`Don't tell the assistant about ${looked.words}`} title="Don't tell the assistant about it" onClick={takeOff}><Icon name="close" /></button>
        </p>
      )}
      <div className="chat-composer">
        <div className="chat-write" {...containerProps}>
          <MentionText
            asset={name}
            place="assistant"
            value={text}
            label="Message to the assistant"
            placeholder="Tell the assistant what to do"
            missing={[]}
            thumbs={false}
            enterSubmits
            pasted={() => store.toAssistant.get().pasted}
            onDraft={onDraft}
            onSave={() => {}}
            onSubmit={send}
          />
          {(!stops || ready) && <button type="button" className="assistant-send" aria-label="Send" title={busy && !waits ? "Send once this is done (Enter)" : "Send (Enter)"} disabled={!ready} onClick={send}><Icon name="up" /></button>}
          {stops && (
            <button type="button" className="assistant-send" aria-label="Stop" title="Stop" disabled={live ? talk.stopping : talk.ending === (work?.answer ?? saying)} onClick={() => (live ? store.stopAsking(name, live) : talk.endWork(work?.answer ?? saying!))}>
              <Icon name="stop" />
            </button>
          )}
        </div>
      </div>
    </div>
  )
}

/** The talk with the project's assistant, and what's said to it next: as wide and high as what holds it. */
export function AssistantTalk({ project }: { project: string }) {
  const { client } = useConnection()
  const queries = useQueryClient()
  const store = useCanvasStore()
  const element = useRef<HTMLDivElement>(null)
  const field = () => element.current?.querySelector<HTMLElement>(".chat-composer [contenteditable]")

  const caret = useSignal(store.assistantCaret)
  useEffect(() => {
    if (!caret) return
    store.assistantCaret.set(false)
    field()?.focus({ preventScroll: true })
  }, [store, caret])

  const { data: now } = useQuery(assistantQuery(client, project))
  // Who it is and whether it can work follow the setting and the machines.
  const { data: machines } = useQuery(machinesQuery(client))
  const { name, view } = useAssistant()
  const follows = [useAssistantSetting(), Boolean(view.ui.noMachine), ...(machines?.machines ?? []).map((machine) => `${machine.name} ${machine.state} ${Boolean(machine.unreachable_since_ms)} ${machine.status?.gpus?.length}`)].join()
  const followed = useRef(follows)
  useEffect(() => {
    if (followed.current === follows) return
    followed.current = follows
    void queries.invalidateQueries({ queryKey: assistantQuery(client, project).queryKey })
  }, [queries, client, project, follows])

  const turns = useMemo(() => turnsOf(view), [view])
  const { turns: said } = useMemo(() => branch(turns, endOf(turns, view.ui.chat)), [turns, view])
  const line = useMemo(() => lineOf(view, turns, said), [view, turns, said])
  // Each message with all that the assistant did for it by itself.
  const messages = useMemo(() => said.reduce<Turn[][]>((all, turn) => (all.length && wentOn(turn) ? all.at(-1)!.push(turn) : all.push([turn]), all), []), [said])
  const talk = useTalk(name, view, said)
  const { live, work, sum, saying } = talk
  const telling = useSignal(store.telling)
  const busy = Boolean(live || work || saying)
  const { list, atEnd, onScroll } = useAtEnd([said, talk.words, talk.thinking, work, sum, line, telling, now?.cannot])

  const inLine = moving(line)
  const goOn = (answer: string) => {
    atEnd.current = true
    void store.sayToChat(name, { say: "go_on", answer, on: [] })
  }

  // What's let go on the talk, or pasted into it, is told by name where the caret last was. A file is a box of the project from then on.
  const [veil, setVeil] = useState(false)
  const mention = (names: string[]) => store.nameIn(name, "assistant", names)
  const bring = (files: File[]) => {
    if (files.length) store.ports.placeFiles(files, { placed: mention })
  }
  useEffect(() => {
    const held = element.current
    const landed = (event: Event) => {
      const { load } = (event as LetGo).detail
      event.stopPropagation()
      const what = load.name ?? (load.take?.from && load.take.number ? `${load.take.from}.${load.take.number}` : undefined)
      if (what) mention([what])
    }
    held?.addEventListener(LET_GO, landed)
    return () => held?.removeEventListener(LET_GO, landed)
  }, [store, name])

  return (
    <div
      ref={element}
      className="assistant-talk"
      onDragEnter={(event) => setVeil(event.dataTransfer.types.includes("Files"))}
      onDragOver={(event) => {
        if (!event.dataTransfer.types.includes("Files")) return
        event.preventDefault()
        event.dataTransfer.dropEffect = "copy"
      }}
      onDragLeave={(event) => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setVeil(false) }}
      onDrop={(event) => {
        setVeil(false)
        if (!event.dataTransfer.types.includes("Files")) return
        event.preventDefault()
        bring([...event.dataTransfer.files])
      }}
      onPasteCapture={(event) => {
        const files = [...event.clipboardData.files]
        if (!files.length || event.clipboardData.types.includes("text/plain")) return
        event.preventDefault()
        event.stopPropagation()
        bring(files)
      }}
    >
      <div className="chat-said" ref={list} role="log" aria-label="Conversation with the assistant" tabIndex={0} onScroll={onScroll}>
        {!said.length && !line.length && !telling.length && <p className="chat-empty">Say what you want to make, or what to change. The assistant writes it up, renders it and goes on from there with you.</p>}
        {messages.map((turns) => <Said key={turns[0]!.id} turns={turns} talk={talk} name={name} busy={busy} onGoOn={goOn} />)}
        {line.length > 0 && (
          <ul className="chat-line" aria-label="Messages in line">
            {line.map((message) => (
              <Waits
                key={message.take}
                name={name}
                message={message}
                first={message === inLine[0]}
                onSend={() => {
                  atEnd.current = true
                  store.changeMessage(name, message.take, { send: { after: inLine.at(-1)?.take ?? said.at(-1)?.id } })
                }}
                onBack={() => {
                  void store.takeBackFromAssistant(message)
                  field()?.focus({ preventScroll: true })
                }}
              />
            ))}
          </ul>
        )}
        {telling.map((one) => <article key={one.take} className="chat-turn"><Asked name={name} asked={one} /></article>)}
        {now?.cannot && <p className="assistant-cannot" role="status">{now.cannot.message}{now.cannot.remedy && <span className="muted"> {now.cannot.remedy}</span>}</p>}
      </div>
      <Foot now={now} talk={talk} field={field} onSend={() => void (atEnd.current = true)} />
      {veil && <div className="dropveil" />}
    </div>
  )
}

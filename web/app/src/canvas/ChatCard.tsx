import { type ReactNode, useEffect, useMemo, useRef, useState } from "react"
import type { MessageNow, ToolField } from "../api/calcifer"
import { CopyButton } from "../ui/Copyable"
import { Icon } from "../ui/Icon"
import { useSignal } from "../ui/signal"
import { AssetEdit } from "./AssetEdit"
import { answered, beside, branch, type ChatUi, endOf, heardOf, lineOf, moving, newestFrom, type Turn, turnsOf, wentOn } from "./chat"
import { useCanvasStore } from "./context"
import { MentionText } from "./MentionText"
import { type Pasted, pastedOf } from "./pasted"
import type { NodeRecord } from "./state"
import { Answer, Asked, Calls, Returns, Summary, useAtEnd, useTalk, Waits } from "./Talk"
import { ToolLine } from "./ToolLine"
import { usePastedRanges } from "./usePastedRanges"

/** A chat in Focus (cl-1462): the conversation, and under it what's said next. */
export function ChatCard({ name, view, field, status }: { name: string; view: NodeRecord; field: ToolField; status: ReactNode }) {
  const store = useCanvasStore()
  const entering = useSignal(store.focusEntering)
  const [settings, setSettings] = useState(false)
  const element = useRef<HTMLDivElement>(null)
  // Counts what's done here: a long question being read whole to edit is let go once something else is.
  const doing = useRef(0)
  useEffect(() => () => void doing.current++, [name])

  const chat = view.ui.chat
  const editing = chat?.editing
  const turns = useMemo(() => turnsOf(view), [view])
  const end = endOf(turns, chat)
  const { turns: said, cut } = useMemo(() => branch(turns, end), [turns, end])
  const line = useMemo(() => lineOf(view, turns, said), [view, turns, said])
  const talk = useTalk(name, view, said)
  const { last, live, work, sum, saying, stopping, words, thinking } = talk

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
  const busy = Boolean(live || (work ? !work.asks || saying === work.answer || !typed.trim() : saying))
  // What's said now goes on once all that is done: an answer, what it calls for, a yes on its way, and what's in line already.
  const inLine = moving(line)
  const behind = inLine.at(-1)?.take ?? live?.id ?? (work && !work.asks ? work.answer : undefined) ?? saying
  const ready = Boolean(typed.trim()) && !(editing?.turn && busy)
  const stops = busy && !(live && talk.written)

  const focusComposer = () => element.current?.querySelector<HTMLElement>(".chat-composer [contenteditable]")?.focus({ preventScroll: true })
  // Hidden while it enters, it can't take the caret: once shown, it does.
  useEffect(() => { if (!entering) focusComposer() }, [entering, name])
  const { list, atEnd, look, onScroll } = useAtEnd([said, words, thinking, status, work, sum, line])

  // What was pasted is told by where it came from (cl-1745), never by comparing words: whatever a paste or a drop brings, but for what was cut,
  // copied or dragged in here, which is what it was.
  const pastedNow = () => store.get(name)?.ui.chat?.pasted ?? []
  const applyComposed = (text: string, parts: Pasted) => {
    store.setDraft(name, field.field, text)
    const now = store.get(name)?.ui.chat
    if (parts.length || now?.pasted?.length) store.patchUi(name, { chat: { ...now, pasted: parts } })
  }
  const { containerProps: writeProps, onDraft: compose } = usePastedRanges({
    getText: inComposer,
    getPasted: pastedNow,
    onChange: applyComposed,
  })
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
  const goOn = (answer: string) => {
    doing.current++
    atEnd.current = true
    void store.sayToChat(name, { say: "go_on", answer, on: [] })
  }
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
        onScroll={onScroll}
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
          const before = turns.find((other) => other.id === turn.after)
          const theirs = turn.calls?.filter((call) => !call.own) ?? []
          let question = index
          while (question > 0 && wentOn(said[question]!)) question--
          const goesOn = index + 1 < said.length && wentOn(said[index + 1]!)
          return (
            <article key={turn.id} className="chat-turn" data-turn={turn.id} data-version={turn.number} data-went-on={wentOn(turn) || undefined} data-writing={turn === live || undefined}>
              {turn.summary && <Summary {...turn.summary} shortOfRam={before?.shortOfRam} />}
              {turn.asked?.returned?.length ? <Returns calls={before?.calls} returned={turn.asked.returned} /> : null}
              {turn.asked && (turn.asked.text.trim() || turn.asked.files?.length) ? <Asked name={name} asked={turn.asked} /> : null}
              <Answer talk={talk} said={said} index={index} before={before} busy={busy} onGoOn={goOn}>
                {theirs.length > 0 && <Calls calls={theirs} onReturn={turn === last && answered(turn) && !work ? (returned) => {
                  doing.current++
                  atEnd.current = true
                  if (editing) leaveEdit()
                  store.ask(name, "", turn, undefined, returned)
                } : undefined} />}
              </Answer>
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
                renders={Boolean(work?.renders)}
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
        <div className="chat-write" {...writeProps}>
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
          {(!stops || ready) && <button type="button" className="run chat-send" aria-label="Send" title="Send (Enter)" disabled={!ready} onClick={send}><Icon name="play" />Send</button>}
          {stops && (
            <button type="button" className="run chat-send" aria-label="Stop" title="Stop" disabled={live ? stopping : talk.ending === (work?.answer ?? saying)} onClick={() => {
                if (live) return store.stopAsking(name, live)
                talk.endWork(work?.answer ?? saying!)
              }}><Icon name="stop" />Stop</button>
          )}
        </div>
      </div>
    </div>
  )
}

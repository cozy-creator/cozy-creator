import { useQuery } from "@tanstack/react-query"
import { useCallback, useEffect } from "react"
import type { Agreed, Called, WorkAsks } from "../api/calcifer"
import { machinesQuery } from "../api/queries"
import { useConnection } from "../app/Connection"
import { usdAnHour } from "../panels/format"
import { called } from "../panels/machines/words"
import { useSignal } from "../ui/signal"
import { useCanvasStore } from "./context"
import { type Card, NewRental } from "./RenderOnNew"

// Every chat has Cozy's functions (cl-1486): Calcifer does what its answers call for, and this says what that was.

/** What an answer's calls of Cozy's own functions did, as each is done. */
export function Did({ calls, working }: { calls: readonly Called[]; working: boolean }) {
  return (
    <ul className="chat-did">
      {calls.filter((call) => call.did).map((call) => <li key={call.id} data-failed={call.failed || undefined}>{call.did}</li>)}
      {working && <li data-working>Working…</li>}
    </ul>
  )
}

/** All that a chat changed on the canvas for the message that answer `question` was the first to, with one Undo for it. */
export function Changed({ question }: { question: string }) {
  const store = useCanvasStore()
  const { history } = store
  useSignal(history.moved)
  useSignal(history.entries)
  const edit = `chat:${question}`
  const made = history.entryOf(edit)
  const missing = !made
  useEffect(() => {
    if (missing) history.ensureObserved(edit)
  }, [history, edit, missing])
  if (!made) return null
  const { words, undone, except } = made
  const said = !undone ? words : except.length ? `Undone, except ${new Intl.ListFormat("en").format(except)}, which changed since` : `Undone: ${words}`
  return (
    <p className="chat-note">
      {said}
      <button type="button" className="tb canvas-control" onClick={() => (undone ? store.redo({ edit }) : store.undo({ edit }))}>{undone ? "Redo" : "Undo"}</button>
    </p>
  )
}

/** What answer `answer` of a chat asks its person before it does it: what that is and, of a render, where and what that costs. */
export function Asks({ name, answer, asks, saying, changed }: { name: string; answer: string; asks: WorkAsks; saying: boolean; changed: boolean }) {
  const store = useCanvasStore()
  const { client } = useConnection()
  const { data } = useQuery(machinesQuery(client))
  const machines = useSignal(store.machineSet).split(",").filter(Boolean)
  const renders = Object.keys(asks.takes ?? {})
  const text = renders.join("\n")
  const most = Math.max(1, ...Object.values(asks.takes ?? {}))
  // biome-ignore lint/correctness/useExhaustiveDependencies: the boxes, as text
  const quote = useCallback(({ on, gpus }: Card) => client.renderQuote(store.projectId!, renders, on, { gpus, n: most }), [client, store, text, most])
  const agree = (card?: Card, agreed?: Agreed) => void store.sayToChat(name, { say: "agree", answer, asked: asks, on: card ? [card.on] : [], gpus: card?.gpus, agreed })
  const where = machines.map((machine) => {
    const held = data?.machines.find((other) => other.name === machine)
    const price = held?.rental ? ` (rented, ${usdAnHour(held.rental.usd_micros_per_hour)}/h)` : ""
    return `${machine === "local" ? "this computer" : held ? called(held) : machine}${price}`
  })
  const homeless = renders.length > 0 && !where.length
  return (
    <div className="chat-asks" role="group" aria-label="It asks you">
      {changed && <p className="warn">The boxes have changed since it asked. This is what it would do now.</p>}
      <p>It wants to {asks.what}{renders.length && where.length ? ` on ${where.length > 1 ? `whichever is free first: ${where.join(", ")}` : where[0]}` : ""}.</p>
      {homeless && <p className="muted">No machine is up. You can rent one for it.</p>}
      <div className="chat-asks-say">
        {homeless
          ? <NewRental quote={quote} disabled={saying} onAgree={agree} />
          : <button type="button" className="tb primary canvas-control" disabled={saying} onClick={() => agree()}>{renders.length ? "Render" : "Yes"}</button>}
        <button type="button" className="tb canvas-control" disabled={saying} onClick={() => void store.sayToChat(name, { say: "refuse", answer, call: asks.call })}>Don't</button>
      </div>
      {saying && <p className="muted">Waiting…</p>}
    </div>
  )
}

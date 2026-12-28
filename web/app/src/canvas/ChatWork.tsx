import { useQuery } from "@tanstack/react-query"
import { useCallback } from "react"
import type { Agreed, Called, DirectorGrant, DirectorProgress, WorkAsks } from "../api/calcifer"
import { machinesQuery } from "../api/queries"
import { useConnection } from "../app/Connection"
import { usdAnHour } from "../panels/format"
import { called } from "../panels/machines/words"
import { useSignal } from "../ui/signal"
import { useCanvasStore } from "./context"
import { type Card, NewRental } from "./RenderOnNew"

// Every chat has Cozy's functions (cl-1486): Calcifer does what its answers call for, and this says what that was.

/** Default explicit budget granted when a person opts into an autonomous sequence director loop (`cl-1848`). */
const DEFAULT_DIRECTOR_GRANT: DirectorGrant = {
  max_retries_per_shot: 2,
  max_session_renders: 12,
  max_anchor_extractions: 6,
  shot_ids: [],
}

/** What an answer's calls of Cozy's own functions did, as each is done. */
export function Did({ calls, working }: { calls: readonly Called[]; working: boolean }) {
  return (
    <ul className="chat-did">
      {calls.filter((call) => call.did).map((call) => <li key={call.id} data-failed={call.failed || undefined}>{call.did}</li>)}
      {working && <li data-working>Working…</li>}
    </ul>
  )
}

/** Live budget & pause control for an active autonomous video director loop (`cl-1848`). */
export function DirectorBar({ name, answer, director, saying }: { name: string; answer: string; director: DirectorProgress; saying: boolean }) {
  const store = useCanvasStore()
  const spend = director.max_usd_micros != null
    ? ` · $${(director.spent_usd_micros / 1_000_000).toFixed(2)} / $${(director.max_usd_micros / 1_000_000).toFixed(2)}`
    : ""
  return (
    <p className="chat-note" role="status">
      Directing: {director.total_renders} / {director.max_session_renders} renders{spend}
      {director.pause_after_current
        ? " · Pausing after current shot…"
        : (
          <button
            type="button"
            className="tb canvas-control"
            disabled={saying}
            onClick={() => void store.sayToChat(name, { say: "pause", answer })}
          >
            Pause after shot
          </button>
        )}
    </p>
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
  const agree = (card?: Card, agreed?: Agreed, director?: DirectorGrant) =>
    void store.sayToChat(name, { say: "agree", answer, asked: asks, on: card ? [card.on] : [], gpus: card?.gpus, agreed, ...(director ? { director } : {}) })
  const where = machines.map((machine) => {
    const held = data?.machines.find((other) => other.name === machine)
    const price = held?.rental ? ` (rented, ${usdAnHour(held.rental.usd_micros_per_hour)}/h)` : ""
    return `${machine === "local" ? "this computer" : held ? called(held) : machine}${price}`
  })
  const homeless = renders.length > 0 && !where.length
  const canDirect = renders.length > 0 && !homeless && asks.what.startsWith("render shot ")
  return (
    <div className="chat-asks" role="group" aria-label="It asks you">
      {changed && <p className="warn">The boxes have changed since it asked. This is what it would do now.</p>}
      <p>It wants to {asks.what}{renders.length && where.length ? ` on ${where.length > 1 ? `whichever is free first: ${where.join(", ")}` : where[0]}` : ""}.</p>
      {homeless && <p className="muted">No machine is up. You can rent one for it.</p>}
      <div className="chat-asks-say">
        {homeless
          ? <NewRental quote={quote} disabled={saying} onAgree={(card, agreed) => agree(card, agreed)} />
          : <button type="button" className="tb primary canvas-control" disabled={saying} onClick={() => agree()}>{renders.length ? "Render" : "Yes"}</button>}
        {canDirect && (
          <button
            type="button"
            className="tb canvas-control"
            disabled={saying}
            title="Allow autonomous render, watch, and revise across this sequence (up to 12 renders, 2 retries/shot)"
            onClick={() => agree(undefined, undefined, DEFAULT_DIRECTOR_GRANT)}
          >
            Direct sequence
          </button>
        )}
        <button type="button" className="tb canvas-control" disabled={saying} onClick={() => void store.sayToChat(name, { say: "refuse", answer, call: asks.call })}>Don't</button>
      </div>
      {saying && <p className="muted">Waiting…</p>}
    </div>
  )
}

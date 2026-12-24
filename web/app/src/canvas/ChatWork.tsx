import { useQuery } from "@tanstack/react-query"
import { useCallback, useState } from "react"
import type { Agreed, Called, WorkRender } from "../api/calcifer"
import { machinesQuery } from "../api/queries"
import { useConnection } from "../app/Connection"
import { usd } from "../panels/format"
import { called } from "../panels/machines/words"
import { useSignal } from "../ui/signal"
import { useCanvasStore } from "./context"
import { NewRental } from "./RenderOnNew"
import type { NodeRecord } from "./state"

// A chat that works on its project (cl-1486): Calcifer does what its answers call for, and this says what that was.

/** `names` as a person says them. */
const listing = (names: readonly string[]) => (names.length < 2 ? names.join() : `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`)

/** Whether a chat's model can call functions at all. */
export const canWork = (fields: readonly { field: string }[] | undefined) => Boolean(fields?.some((field) => field.field === "tools"))

/** Lets chat `name` look at the project and change it, or no longer. */
export function LetsWork({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  return (
    <div className="chat-lets">
      <label className="slide toggle-row">
        <span className="ctl-name">Let it work on this project</span>
        <input className="toggle-switch canvas-control" type="checkbox" role="switch" checked={view.asset?.works_on_project ?? false} onChange={(event) => store.letWork(name, event.target.checked)} />
      </label>
      <p className="muted">It can look at your boxes, change them, and make new ones. Undo takes back anything it does. It asks you before it renders.</p>
    </div>
  )
}

/** What an answer's calls of Cozy's own functions did, as each is done. */
export function Did({ calls, working }: { calls: readonly Called[]; working: boolean }) {
  return (
    <ul className="chat-did">
      {calls.filter((call) => call.did).map((call) => <li key={call.id} data-failed={call.failed || undefined}>{call.did}</li>)}
      {working && <li>Working…</li>}
    </ul>
  )
}

/** The render a chat asks for, which waits for its person: what it makes, where, and what that costs. */
export function AsksToRender({ name, asks }: { name: string; asks: WorkRender }) {
  const store = useCanvasStore()
  const { client } = useConnection()
  const { data } = useQuery(machinesQuery(client))
  const machines = useSignal(store.machineSet).split(",").filter(Boolean)
  const [saying, setSaying] = useState(false)
  const [changed, setChanged] = useState(false)
  const takes = Object.entries(asks.takes)
  const names = takes.map(([box]) => box)
  const text = names.join("\n")
  const most = Math.max(...takes.map(([, n]) => n))
  // biome-ignore lint/correctness/useExhaustiveDependencies: the boxes, as text
  const quote = useCallback((on: string) => client.renderQuote(store.projectId!, names, on, { n: most }), [client, store, text, most])
  const say = async (said: Parameters<typeof store.sayToChat>[1]) => {
    setSaying(true)
    const now = await store.sayToChat(name, said)
    setSaying(false)
    // It would make something else by now: nothing went, and it asks again.
    setChanged(Boolean(now?.some((work) => work.asks?.call === asks.call)))
  }
  const agree = (on: string[], agreed?: Agreed) => void say({ say: "render", asked: asks, on, ...(agreed && { agreed }) })
  const where = machines.map((machine) => {
    const held = data?.machines.find((other) => other.name === machine)
    const price = held?.rental ? ` (rented, ${usd(held.rental.usd_micros_per_hour)}/h)` : ""
    return `${machine === "local" ? "this computer" : held ? called(held) : machine}${price}`
  })
  return (
    <div className="chat-asks" role="group" aria-label="Render">
      {changed && <p className="warn">The boxes have changed since it asked. This is what it would render now.</p>}
      <p>It wants to render {listing(takes.map(([box, n]) => (n > 1 ? `${box} (${n} takes)` : box)))}{where.length ? ` on ${where.length > 1 ? `whichever is free first: ${where.join(", ")}` : where[0]}` : ""}.</p>
      {!where.length && <p className="muted">No machine is up. You can rent one for it.</p>}
      <div className="chat-asks-say">
        {where.length
          ? <button type="button" className="tb primary canvas-control" disabled={saying} onClick={() => agree([])}>Render</button>
          : <NewRental quote={quote} onAgree={(on, agreed) => agree([on], agreed)} />}
        <button type="button" className="tb canvas-control" disabled={saying} onClick={() => void say({ say: "refuse", call: asks.call })}>Don't</button>
      </div>
    </div>
  )
}

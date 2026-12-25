import { useQuery } from "@tanstack/react-query"
import { useCallback, useState } from "react"
import type { Agreed, Called, WorkAsks, WorkSay } from "../api/calcifer"
import { machinesQuery } from "../api/queries"
import { useConnection } from "../app/Connection"
import { usd } from "../panels/format"
import { called } from "../panels/machines/words"
import { useSignal } from "../ui/signal"
import { ownFunctions } from "./chat"
import { useCanvasStore } from "./context"
import { type Card, NewRental } from "./RenderOnNew"
import { valueIn } from "./shown"
import type { NodeRecord } from "./state"

// A chat with functions of Cozy's (cl-1486): Calcifer does what its answers call for, and this says what that was.

/** `names` as a person says them. */
const listing = (names: readonly string[]) => (names.length < 2 ? names.join() : `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`)

/** Whether a chat's model can call functions at all. */
export const canWork = (fields: readonly { field: string }[] | undefined) => Boolean(fields?.some((field) => field.field === "tools"))

/** Gives chat `name` all of Cozy's functions, or those it had, or none. A file can give it some. */
export function LetsWork({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  const { client } = useConnection()
  const project = store.projectId!
  const { data: all } = useQuery({ queryKey: ["functions", project], queryFn: () => client.functions(project), staleTime: Infinity })
  const has = ownFunctions(valueIn(view, "tools"))
  const some = all && has.length > 0 && has.length < all.length
  return (
    <div className="chat-lets">
      <label className="slide toggle-row">
        <span className="ctl-name">Let it work on this project</span>
        <input className="toggle-switch canvas-control" type="checkbox" role="switch" checked={has.length > 0} disabled={!all} onChange={(event) => store.giveFunctions(name, event.target.checked ? all!.map((one) => one.name) : [])} />
      </label>
      <p className="muted">
        {some
          ? `It has only these of Cozy's functions: ${listing(has)}.`
          : "It can look at your boxes, change them, and make new ones. Undo takes back anything it does. It asks you before it renders."}
      </p>
    </div>
  )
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

/** What answer `answer` of a chat asks its person before it does it: what that is and, of a render, where and what that costs. */
export function Asks({ name, answer, asks }: { name: string; answer: string; asks: WorkAsks }) {
  const store = useCanvasStore()
  const { client } = useConnection()
  const { data } = useQuery(machinesQuery(client))
  const machines = useSignal(store.machineSet).split(",").filter(Boolean)
  const [saying, setSaying] = useState(false)
  const [changed, setChanged] = useState(false)
  const renders = Object.keys(asks.takes ?? {})
  const text = renders.join("\n")
  const most = Math.max(1, ...Object.values(asks.takes ?? {}))
  // biome-ignore lint/correctness/useExhaustiveDependencies: the boxes, as text
  const quote = useCallback(({ on, gpus }: Card) => client.renderQuote(store.projectId!, renders, on, { gpus, n: most }), [client, store, text, most])
  const say = async (said: WorkSay) => {
    setSaying(true)
    const now = await store.sayToChat(name, said)
    setSaying(false)
    // It would come to something else by now: nothing was done, and it asks again.
    setChanged(Boolean(now?.some((work) => work.answer === answer && work.asks?.call === asks.call)))
  }
  const agree = (card?: Card, agreed?: Agreed) => void say({ say: "agree", answer, asked: asks, on: card ? [card.on] : [], gpus: card?.gpus, agreed })
  const where = machines.map((machine) => {
    const held = data?.machines.find((other) => other.name === machine)
    const price = held?.rental ? ` (rented, ${usd(held.rental.usd_micros_per_hour)}/h)` : ""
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
          ? <NewRental quote={quote} onAgree={agree} />
          : <button type="button" className="tb primary canvas-control" disabled={saying} onClick={() => agree()}>{renders.length ? "Render" : "Yes"}</button>}
        <button type="button" className="tb canvas-control" disabled={saying} onClick={() => void say({ say: "refuse", answer, call: asks.call })}>Don't</button>
      </div>
    </div>
  )
}

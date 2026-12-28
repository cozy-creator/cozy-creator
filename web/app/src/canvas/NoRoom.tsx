import { useQuery, useQueryClient } from "@tanstack/react-query"
import { AS_WRITTEN } from "../ui/errorCopy"
import { useCallback, useState } from "react"
import type { NoRoom, Rented } from "../api/calcifer"
import { projectQuery } from "../api/queries"
import { useConnection } from "../app/Connection"
import { Order } from "../panels/machines/Rent"
import { order, place } from "../panels/machines/order"
import { useRemovable } from "../panels/machines/removable"
import { called, cards, stableName } from "../panels/machines/words"
import type { Project } from "../types"
import { say } from "../ui/notes"
import { useSignal } from "../ui/signal"
import { useCanvasStore } from "./context"
import { type Card, NewRental } from "./RenderOnNew"

const pinned = (project: Project) => project.machines ?? []

/** A render its machine's disk has no room for (cl-1175, cl-1762): how much it lacks and why, and the two ways out, each a click: a model
 *  to remove, least recently used first, and a machine rented for it; if only its prompt's rewriter has none, also without that. It goes on
 *  by itself once there's room, or a machine that can run it. */
export function NoRoomNotice({ name, held }: { name: string; held: NoRoom }) {
  const store = useCanvasStore()
  const { missed } = held
  const [renting, setRenting] = useState(Boolean(missed))
  const { models, rows } = useRemovable(held.machine, held.models)
  if (renting) {
    return (
      <div className="status no-room canvas-control" role="group" aria-label="Render on a new rental">
        <div>
          {missed && <p role="alert">{missed.line}</p>}
          <p>{held.why}</p>
          <RentFor name={name} again={missed?.sku ? { on: `new:${missed.sku}`, gpus: missed.gpus ?? undefined } : undefined} onRented={() => setRenting(false)} />
          <button type="button" className="act canvas-control" onClick={() => setRenting(false)}>
            Back
          </button>
        </div>
      </div>
    )
  }
  return (
    <div className="status no-room canvas-control" role="group" aria-label="Waiting for disk space">
      <div>
        {missed && <p role="alert">{missed.line}</p>}
        <p>{held.why}</p>
        <p className="muted">{held.detail}</p>
        <p className="muted">
          {held.short && models.length ? `Remove a model you don't need, or free ${held.short} otherwise: it then renders by itself.` : held.ways}
        </p>
        <div className="ways">
          <button type="button" className="tb primary canvas-control" onClick={() => setRenting(true)}>
            Render on a new rental
          </button>
          {held.rewriter && (
            <button type="button" className="tb canvas-control" title={`This render goes without ${held.rewriter}. The next one asks for it again.`} onClick={() => store.sendAsWritten(name)}>
              {AS_WRITTEN}
            </button>
          )}
        </div>
      </div>
      {rows}
    </div>
  )
}

/** A machine rented for render `name`, which waits and goes there once it's up: the card picked, its price for this render, and one click.
 *  `again`: the card of the one that never came, whose price is here at once. */
function RentFor({ name, again, onRented }: { name: string; again?: Card; onRented: () => void }) {
  const { client, stream } = useConnection()
  const store = useCanvasStore()
  const queries = useQueryClient()
  const now = useSignal(order)
  const id = store.projectId ?? ""
  const { data: only } = useQuery({ ...projectQuery(client, stream, id), enabled: Boolean(id), select: pinned })
  const quote = useCallback((card: Card) => store.renderQuote(name, card), [store, name])
  const rented = async ({ machine }: Rented, sku?: string) => {
    const rental = stableName(machine)
    const card = sku ? `the new ${cards(sku)}` : "the new rental"
    void queries.invalidateQueries({ queryKey: ["machines"] })
    onRented()
    try {
      // A project that renders on chosen machines alone renders on this one too.
      if (only?.length) await client.setMachines(id, [...only, rental])
      say(`${name} renders on ${card} once it's up. If none is to be had, the box says so within a few minutes.`)
    } catch (error) {
      say(`${called(machine)} is rented, but this project doesn't render on it yet`, error)
    }
  }
  if (now.state !== "idle") return <Order onRented={(machine) => void rented(machine)} />
  return (
    <NewRental
      quote={quote}
      first={again}
      onAgree={(card, _, quote) => {
        order.set({ state: "quoted", order: { sku: card.on.slice("new:".length), gpus: card.gpus }, quote, key: `rent-${crypto.randomUUID()}` })
        void place(client).then((machine) => machine && rented(machine, card.on.slice("new:".length)))
      }}
    />
  )
}

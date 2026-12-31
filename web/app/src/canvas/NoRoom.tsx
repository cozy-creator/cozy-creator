import { useQuery, useQueryClient } from "@tanstack/react-query"
import { AS_WRITTEN } from "../ui/errorCopy"
import { useCallback, useState } from "react"
import type { Asks, Budget, MissedRental, NoRoom, Rented } from "../api/calcifer"
import { machinesQuery, projectQuery } from "../api/queries"
import { useConnection } from "../app/Connection"
import { diskBytes } from "../panels/format"
import { Order } from "../panels/machines/Rent"
import { order, place } from "../panels/machines/order"
import { useRemovable } from "../panels/machines/removable"
import { named, stableName } from "../panels/machines/words"
import type { Project } from "../types"
import { here } from "../ui/inPlace"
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
  const budget = useBudget(held.budget)
  if (renting) return <RentInstead name={name} missed={missed} why={held.why} onDone={() => setRenting(false)} />
  return (
    <div className="status no-room canvas-control" role="group" aria-label="Waiting for disk space">
      <div>
        {missed && <p role="alert">{missed.line}</p>}
        <p>{held.why}</p>
        <p className="muted">{held.detail}</p>
        {held.budget ? (
          <p>
            Let them use up to <BudgetField value={budget.value} onChange={budget.setValue} />
            {models.length > 0 && ", or remove one you don't need"}.
          </p>
        ) : (
          <p className="muted">
            {held.short && models.length ? `Remove a model you don't need, or free ${held.short} otherwise: it then renders by itself.` : held.ways}
          </p>
        )}
        {budget.over && <p className="muted">{budget.over}</p>}
        <div className="ways">
          {held.budget && (
            <button type="button" className="tb primary canvas-control" disabled={budget.bytes === undefined} onClick={() => store.agreeToDownloads(name, undefined, budget.bytes)}>
              OK, render
            </button>
          )}
          <button type="button" className={`tb ${held.budget ? "" : "primary"} canvas-control`} onClick={() => setRenting(true)}>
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

const GB = 1e9

/** How much of this computer Cozy's models may take, in GB, inside the sentence that says it. */
export function BudgetField({ value, placeholder, onChange }: { value: string; placeholder?: string; onChange: (value: string) => void }) {
  return (
    <span className="budget-gb">
      <input className="budget canvas-control" inputMode="decimal" aria-label="GB for Cozy's models" placeholder={placeholder} value={value} size={Math.max(3, value.length)} onChange={(event) => onChange(event.target.value.replace(/[^\d.]/g, "").slice(0, 13))} /> GB
    </span>
  )
}

/** A budget as it's written: what it comes to (none: the disk has no such room, or nothing is written), that it's `over` what the disk has,
 *  or too `small` for no question to be asked. */
function useBudget(budget?: Budget | null) {
  const offered = budget ? String(budget.offered_bytes / GB) : ""
  // Until it's written over it's what is offered now, which can come or grow while the notice stands.
  const [written, setValue] = useState<string>()
  const value = written ?? offered
  if (!budget) return { value, setValue, bytes: undefined }
  const bytes = value === offered ? budget.offered_bytes : Math.round(Number(value) * GB)
  const over = bytes > budget.most_bytes ? `The disk has room for up to ${Math.floor(budget.most_bytes / GB)} GB.` : undefined
  const small = bytes < budget.enough_bytes ? `Running well on your own computer takes about ${diskBytes(budget.enough_bytes)}. With less, Cozy asks before each download.` : undefined
  return { value, setValue, bytes: over || !bytes ? undefined : bytes, over, small }
}

/** Before Cozy's models come to a person's own computer (cl-1762): how much of it they may take, told once and changed right here, and one
 *  press lets the render go on. With less than Cozy needs to run well, each render that downloads asks. */
export function AsksNotice({ name, asks, chat = false }: { name: string; asks: Asks; /** For a message in its video's chat, which no rental is ordered for. */ chat?: boolean }) {
  const store = useCanvasStore()
  const { missed } = asks
  // The disk has no room for it, whatever they agree to.
  const short = asks.short_bytes > 0
  const [renting, setRenting] = useState(Boolean(missed))
  const budget = useBudget(asks.budget)
  if (renting) return <RentInstead name={name} missed={missed} why={asks.detail} onDone={() => setRenting(false)} />
  return (
    <div className="status no-room canvas-control" role="group" aria-label="Before it downloads">
      <div>
        {asks.budget ? (
          <p>
            Cozy keeps its models on this computer, up to <BudgetField value={budget.value} onChange={budget.setValue} />.
          </p>
        ) : (
          <p>{asks.line}</p>
        )}
        <p className="muted">{asks.detail}</p>
        {(budget.over ?? budget.small) && <p className="muted">{budget.over ?? budget.small}</p>}
        {short && <p className="muted">Free {diskBytes(asks.short_bytes)} more and it goes on here.</p>}
        <div className="ways">
          {!short && (
            <button type="button" className="tb primary canvas-control" disabled={Boolean(asks.budget) && budget.bytes === undefined} onClick={() => store.agreeToDownloads(name, asks, budget.bytes)}>
              {asks.budget ? "OK" : `Download ${asks.size}`}
              {chat ? (asks.budget ? ", go on" : " and go on") : asks.budget ? ", render" : " and render"}
            </button>
          )}
          {!chat && (
            <button type="button" className={`tb ${short ? "primary" : ""} canvas-control`} onClick={() => setRenting(true)}>
              Render on a new rental
            </button>
          )}
        </div>
      </div>
    </div>
  )
}

/** A render none of its machines can run (cl-1279, cl-1585): why, and a machine rented for it. */
export function NoMachineNotice({ name, line }: { name: string; line: string }) {
  const [renting, setRenting] = useState(false)
  const [rented, setRented] = useState<string>()
  const coming = useComing(rented)
  // Until Calcifer counts the new one in, which takes this notice away.
  if (coming) return <div className="status mak">It renders on the new rental once that's up.</div>
  if (renting) return <RentInstead name={name} why={line} onDone={() => setRenting(false)} onRented={(rental) => { setRented(rental); setRenting(false) }} />
  return (
    <div className="status no-room canvas-control" role="group" aria-label="Waiting for a machine">
      <div>
        <p>{line}</p>
        <div className="ways">
          <button type="button" className="tb primary canvas-control" onClick={() => setRenting(true)}>
            Render on a new rental
          </button>
        </div>
      </div>
    </div>
  )
}

/** Whether `rental` is there, not on its way out, and one this project renders on. */
function useComing(rental: string | undefined): boolean {
  const { client, stream } = useConnection()
  const id = useCanvasStore().projectId ?? ""
  const { data: only } = useQuery({ ...projectQuery(client, stream, id), enabled: Boolean(id), select: pinned })
  const { data: machine } = useQuery({ ...machinesQuery(client), select: (list) => list.machines.find((one) => rental && named(one, rental)) ?? null })
  return Boolean(machine && machine.state !== "ending" && machine.state !== "ended" && only && (!only.length || only.includes(machine.name)))
}

/** The other way for a render that waits: a machine rented for it. */
function RentInstead({ name, missed, why, onDone, onRented = onDone }: { name: string; missed?: MissedRental | null; why: string; onDone: () => void; onRented?: (rental: string) => void }) {
  return (
    <div className="status no-room canvas-control" role="group" aria-label="Render on a new rental">
      <div>
        {missed && <p role="alert">{missed.line}</p>}
        <p>{why}</p>
        <RentFor name={name} again={missed?.sku ? { on: `new:${missed.sku}`, gpus: missed.gpus ?? undefined } : undefined} onRented={onRented} />
        <button type="button" className="act canvas-control" onClick={onDone}>
          Back
        </button>
      </div>
    </div>
  )
}

/** A machine rented for render `name`, which waits and goes there once it's up: the card picked, its price for this render, and one click.
 *  `again`: the card of the one that never came, whose price is here at once. */
function RentFor({ name, again, onRented }: { name: string; again?: Card; onRented: (rental: string) => void }) {
  const { client, stream } = useConnection()
  const store = useCanvasStore()
  const queries = useQueryClient()
  const now = useSignal(order)
  const id = store.projectId ?? ""
  const { data: only } = useQuery({ ...projectQuery(client, stream, id), enabled: Boolean(id), select: pinned })
  const quote = useCallback((card: Card) => store.renderQuote(name, card, store.held(name)), [store, name])
  const rented = async ({ machine }: Rented) => {
    const rental = stableName(machine)
    void queries.invalidateQueries({ queryKey: ["machines"] })
    onRented(rental)
    try {
      // A project that renders on chosen machines alone renders on this one too.
      const { said } = only?.length ? await client.setMachines(id, [...only, rental]) : {}
      if (said?.length) here(said.join(" "), undefined, { box: name })
    } catch (error) {
      here("The new rental doesn't belong to this project's machines yet", error, { box: name })
    }
  }
  if (now.state !== "idle") return <Order onRented={(machine) => void rented(machine)} />
  return (
    <NewRental
      quote={quote}
      first={again}
      onAgree={(card, _, quote) => {
        const displayName = quote.display_name?.trim() || undefined
        order.set({ state: "quoted", order: { sku: card.on.slice("new:".length), gpus: card.gpus }, displayName, quote, key: `rent-${crypto.randomUUID()}` })
        void place(client).then((machine) => machine && rented(machine))
      }}
    />
  )
}

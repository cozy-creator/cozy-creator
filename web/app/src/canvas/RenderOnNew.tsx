import { useQuery } from "@tanstack/react-query"
import { useCallback, useEffect, useRef, useState } from "react"
import { Link } from "react-router-dom"
import type { Agreed, Quote, RunQuote } from "../api/calcifer"
import { rentalSkusQuery } from "../api/queries"
import { useConnection } from "../app/Connection"
import { useTo } from "../app/project"
import { Failure, useCanRent } from "../panels/common"
import { agreeable, cardAt, counted, fewest, GpuCount, NewOptions, offered, QuoteNotes } from "../panels/machines/quote"
import { Icon } from "../ui/Icon"
import { pressBeganOutside } from "../ui/press"
import { useCanvasStore } from "./context"
import type { Also } from "./CanvasStore"

/** A notice's ✕, top right. */
export function CloseInPlace({ onClose }: { onClose: () => void }) {
  return (
    <button type="button" className="tb canvas-control in-place-close" aria-label="Close" title="Close" onClick={onClose}>
      <Icon name="close" />
    </button>
  )
}

/** Those open now, the last on top: Escape is that one's, and first of all a list of names' open over it. */
const openNow: object[] = []

/** A surface opened in place closes on Escape, or on a click whose press began outside it and its opener (`inside`): a press that begins
 *  inside and ends outside leaves it open (Paul, 11-12). Slow here's and Waits for a machine's alike. */
export function useClosesInPlace(open: boolean, inside: (element: Element) => boolean, close: () => void) {
  const said = useRef({ inside, close })
  said.current = { inside, close }
  useEffect(() => {
    if (!open) return
    const me = {}
    openNow.push(me)
    const click = (event: MouseEvent) => {
      const { inside, close } = said.current
      if (event.button === 0 && event.target instanceof Element && !inside(event.target) && pressBeganOutside(inside)) close()
    }
    const key = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented || openNow.at(-1) !== me || document.querySelector(".name-menu")) return
      event.preventDefault()
      event.stopPropagation()
      said.current.close()
    }
    document.addEventListener("click", click, true)
    window.addEventListener("keydown", key, true)
    return () => {
      openNow.splice(openNow.indexOf(me), 1)
      document.removeEventListener("click", click, true)
      window.removeEventListener("keydown", key, true)
    }
  }, [open])
}

/**
 * Render `name` on a new rental, in place where it's offered (Slow here, Waits for a machine: cl-1066). The person picks the card
 * (cl-1548). Its price is Calcifer's for exactly this render (`render-quotes`: one rental for all it sends), said on its button as the run
 * form says one, and pressing it agrees to that price and renders there. `waiting`: the render waiting for a machine it goes on as, its
 * take and pickup kept. Never a pop-up: it sits in the notice it was opened in, whose ✕ closes it; agreed, `onDone`.
 */
export function RenderOnNew({ name, waiting, onDone }: { name: string; waiting?: Also; onDone: () => void }) {
  const store = useCanvasStore()
  const quote = useCallback((card: Card) => store.renderQuote(name, card, waiting), [store, name, waiting])
  return <NewRental quote={quote} onAgree={(card, agreed) => {
    store.run(name, { ...waiting, ...card, agreed })
    onDone()
  }} />
}

/** A card picked, as an ask names it (`new:<card>`), and its count where that isn't one. */
export interface Card {
  on: string
  gpus?: number
}

/** A new rental chosen for a render, at the price `quote` says, which pressing its button agrees to. No card is picked for the person,
 *  but the one another try is for (`first`); another one, or another count, takes the price away until its own comes. */
export function NewRental({ quote, first, disabled, onAgree }: { quote: (card: Card) => Promise<RunQuote | null>; first?: Card; disabled?: boolean; onAgree: (card: Card, agreed: Agreed, quote: Quote) => void }) {
  const { client } = useConnection()
  const to = useTo()
  const signedIn = useCanRent()
  const { data: skus, error: unlisted } = useQuery({ ...rentalSkusQuery(client), enabled: signedIn })
  const [card, setCard] = useState<Card | null>(first ?? null)
  const [quoted, setQuoted] = useState<{ card: Card; answer: RunQuote | null } | null>(null)
  const [failed, setFailed] = useState<{ card: Card; error: unknown } | null>(null)
  // Asked for each card picked; an answer for one no longer picked is dropped.
  useEffect(() => {
    if (!card) return
    let live = true
    quote(card).then(
      (answer) => live && setQuoted({ card, answer }),
      (error) => live && setFailed({ card, error }),
    )
    return () => {
      live = false
    }
  }, [quote, card])
  if (!signedIn) {
    return (
      <div className="on-new">
        <div className="row">
          <span className="muted">Sign in to rent a GPU.</span>
          {!client.transport.channel && (
            <Link className="tb primary canvas-control" to={to("account")}>
              Sign in
            </Link>
          )}
        </div>
      </div>
    )
  }
  const current = card && quoted?.card === card ? quoted : null
  const answer = current?.answer
  const error = card && failed?.card === card && !current ? failed.error : null
  return (
    <div className="on-new">
      <div className="row">
        <select
          className="field"
          aria-label="New rental"
          value={card?.on ?? ""}
          onChange={(event) => setCard({ on: event.target.value, gpus: fewest(cardAt(skus, event.target.value)) })}
        >
          <option value="" disabled>
            Choose a card to rent
          </option>
          <NewOptions skus={skus?.filter((sku) => sku.vram_gb > 0)} />
        </select>
        {card && <GpuCount sku={cardAt(skus, card.on)} gpus={card.gpus} onChange={(gpus) => setCard({ on: card.on, gpus: counted(gpus) })} />}
        {card && current && !answer && <span className="muted">Nothing it renders needs a machine.</span>}
        {card && !(current && !answer) && (
          <button
            type="button"
            className="tb primary canvas-control"
            disabled={disabled || !answer || !agreeable(answer)}
            onClick={() => {
              if (answer?.quote.agreed) onAgree(card, answer.quote.agreed, answer.quote)
            }}
          >
            {answer ? `Render on a new ${offered(answer)}` : error ? "No price" : "Getting the price…"}
          </button>
        )}
      </div>
      {answer && <QuoteNotes quote={answer} />}
      <Failure error={error} lead="Couldn't get a price" />
      <Failure error={skus ? null : unlisted} lead="Couldn't get the cards for rent" />
    </div>
  )
}

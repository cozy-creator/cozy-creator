import type { RentalSku, RunQuote } from "../../api/calcifer"
import { usdAnHour } from "../format"
import { cards } from "./words"

/** A new rental's offer as its button states it, `RTX A4000 at $0.25/h`: pressing that button is agreeing to it. */
export const offered = (quote: RunQuote) => `${cards(quote.sku, quote.gpus, quote.quote.display_name)} at ${usdAnHour(quote.quote.usd_micros_per_hour)}/h`

/** Whether the Hub stated a price that can be agreed to. */
export const agreeable = (quote: RunQuote | null | undefined) => Boolean(quote?.quote.agreed)

/** What a quote says beside its price: what is still open, what the Hub warns of, a price it didn't confirm, and what renting costs. The
 *  run form's and a render's new rental alike (cl-1066). */
export function QuoteNotes({ quote }: { quote: RunQuote }) {
  return (
    <div className="quoted">
      {quote.note && <p className="muted">{quote.note}</p>}
      {quote.quote.warnings?.map((warning) => (
        <p className="warn" key={warning}>
          {warning}
        </p>
      ))}
      {!agreeable(quote) && <p className="warn">Cozy Creator didn't confirm this price, so you can't rent it from here.</p>}
      <p className="muted">You pay for it until you end it. It also ends by itself after 15 minutes idle.</p>
    </div>
  )
}

const place = (sku: RentalSku) => `new:${sku.name.toLowerCase()}`

/** The card a new rental's place (`new:<card>`) names, of those for rent. */
export const cardAt = (skus: RentalSku[] | undefined, on: string) => skus?.find((sku) => place(sku) === on)

/** The fewest GPUs a card is rented with, as an ask says it: naming none is one, or none of the CPU product (as the CLI). */
export const fewest = (sku: RentalSku | undefined) => counted(sku?.widths[0]?.accelerator_count)

export const counted = (gpus: number | undefined) => (gpus && gpus > 1 ? gpus : undefined)

/** A select's new rentals: each card for rent now, by its price an hour. The person picks the card (cl-1548). */
export function NewOptions({ skus }: { skus: RentalSku[] | undefined }) {
  return (
    <>
      {skus?.map((sku) => (
        <option key={sku.name} value={place(sku)}>
          A new {cards(sku.name, sku.widths[0]?.accelerator_count, sku.display_name)} rental, {usdAnHour(sku.widths[0]?.price_usd_micros_per_hour ?? 0)}/h
        </option>
      ))}
    </>
  )
}

/** How many of a card to rent, where it comes in more than one count. */
export function GpuCount({ sku, gpus, onChange }: { sku: RentalSku | undefined; gpus: number | undefined; onChange: (gpus: number) => void }) {
  if (!sku || sku.widths.length < 2) return null
  return (
    <select className="field" aria-label={`GPUs for ${cards(sku.name, undefined, sku.display_name)}`} value={gpus ?? sku.widths[0].accelerator_count} onChange={(event) => onChange(Number(event.target.value))}>
      {sku.widths.map((choice) => (
        <option key={choice.accelerator_count} value={choice.accelerator_count}>
          {choice.accelerator_count}×
        </option>
      ))}
    </select>
  )
}

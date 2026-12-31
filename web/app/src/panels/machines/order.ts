import { ApiError, type Client } from "../../api/client"
import type { Quote, Rented } from "../../api/calcifer"
import type { Rent } from "../../types"
import { signal } from "../../ui/signal"

export type RefusalKind = "price_rose" | "stale_quote" | "hub_unavailable" | "other"

/**
 * The one paid order this tab is asking, outside any component: closing the drawer doesn't forget it, and clicking twice can't place two.
 * One stated price is one key: `placing` is entered before anything awaits, the only way to place is from `quoted`, and asking again after a
 * lost answer is the same order, which Calcifer answers once.
 */
export type Order =
  | { state: "idle" }
  | { state: "quoting"; order: Rent; displayName?: string }
  | { state: "quoted"; order: Rent; displayName?: string; quote: Quote; key: string }
  | { state: "placing"; order: Rent; displayName?: string; quote: Quote; key: string }
  /** The answer was lost, so it may stand: it asks again under its key, or the list shows it. */
  | { state: "uncertain"; order: Rent; displayName?: string; quote: Quote; key: string; error: unknown }
  /** Definitely nothing was rented. */
  | { state: "refused"; order: Rent; displayName?: string; error: unknown; reason: RefusalKind }

export const order = signal<Order>({ state: "idle" })

const PRICE_ROSE_CODES = new Set(["rental.price_rose", "price_rose"])

const STALE_QUOTE_CODES = new Set([
  "quote_expired",
  "rental.quote_expired",
  "offer_unavailable",
  "rental.offer_unavailable",
  "offer_taken",
  "rental.offer_taken",
  "quote_stale",
  "rental.quote_stale",
  "quote_unagreed",
  "price_changed",
  "rental.price_changed",
])

const HUB_UNAVAILABLE_CODES = new Set([
  "hub_unavailable",
  "hub_unreachable",
  "hub_slow",
  "hub_answer",
  "service_unavailable",
  "bad_gateway",
  "gateway_timeout",
  "internal_error",
  "network_error",
  "timeout",
])

const LOCAL_UNAVAILABLE_CODES = new Set(["calcifer_stopping", "rental_order_pending"])

const HUB_5XX_CODE_RE = /^http_5\d\d$/
const HUB_UNAVAILABLE_MESSAGE_RE =
  /something went wrong on our side|couldn't reach |bad gateway|service unavailable|gateway timeout/i

function errorCodes(error: ApiError): string[] {
  const codes: string[] = []
  if (error.body.code) codes.push(error.body.code.toLowerCase())
  if (error.body.cause) codes.push(error.body.cause.toLowerCase())
  return codes
}

/** Whether the answer says nothing about the order: it may have been placed. A refusal said by Calcifer rented nothing. */
export const lost = (error: unknown) =>
  error instanceof TypeError ||
  (error instanceof ApiError && (error.body.kind === "unavailable" || error.body.kind === "internal"))

/** The Hub says rentals, or this machine's, are paused: a sentence for the person, shown as it is. */
export const paused = (error: unknown) =>
  error instanceof ApiError && errorCodes(error).some((code) => code === "rental.paused" || code === "rental.sku_paused")

/** Whether an error is a Hub 5xx / communication / unavailability failure rather than a stale quote or account/stock refusal. */
export function isHubUnavailable(error: unknown): boolean {
  if (error instanceof TypeError) return true
  if (!(error instanceof ApiError)) return false
  const codes = errorCodes(error)
  if (codes.some((code) => LOCAL_UNAVAILABLE_CODES.has(code))) return false
  if (codes.some((code) => PRICE_ROSE_CODES.has(code) || STALE_QUOTE_CODES.has(code))) return false
  if (error.body.kind === "unavailable" || error.body.kind === "internal") return true
  if (error.status === 408 || error.status === 429) return true
  if (error.status >= 500 && error.status !== 501 && error.status !== 505 && error.status !== 507) return true
  if (
    codes.some(
      (code) =>
        HUB_UNAVAILABLE_CODES.has(code) ||
        (HUB_5XX_CODE_RE.test(code) && code !== "http_501" && code !== "http_505" && code !== "http_507"),
    )
  ) {
    return true
  }
  return (
    error.body.kind !== "capacity" &&
    error.body.kind !== "credential" &&
    error.body.kind !== "forbidden" &&
    HUB_UNAVAILABLE_MESSAGE_RE.test(error.body.message)
  )
}

export function classifyRefusal(error: unknown): RefusalKind {
  if (error instanceof ApiError) {
    const codes = errorCodes(error)
    if (codes.some((code) => PRICE_ROSE_CODES.has(code))) return "price_rose"
    if (codes.some((code) => STALE_QUOTE_CODES.has(code))) return "stale_quote"
  }
  if (isHubUnavailable(error)) return "hub_unavailable"
  return "other"
}

const cleanName = (name?: string | null) => name?.trim() || undefined

export async function quote(client: Client, asked: Rent, displayName?: string) {
  const now = order.get()
  if (now.state === "placing" || now.state === "uncertain") return
  const initialName = cleanName(displayName)
  order.set({ state: "quoting", order: asked, displayName: initialName })
  try {
    const quote = await client.rentalQuote(asked)
    // Asked again meanwhile, for something else: that one's answer counts.
    const current = order.get()
    if (current.state === "quoting" && current.order === asked) {
      order.set({ state: "quoted", order: asked, displayName: cleanName(quote.display_name) ?? initialName, quote, key: `rent-${crypto.randomUUID()}` })
    }
  } catch (error) {
    const current = order.get()
    if (current.state === "quoting" && current.order === asked) {
      order.set({ state: "refused", order: asked, displayName: initialName, error, reason: classifyRefusal(error) })
    }
  }
}

/** The stated price's one click, or asking again under the same key after a lost answer. Nothing else calls `rent`. */
export async function place(client: Client): Promise<Rented | undefined> {
  const now = order.get()
  if (now.state !== "quoted" && now.state !== "uncertain") return undefined
  const { order: asked, displayName, quote: stated, key } = now
  // With nothing to hold it to, an order would rent at any price: Calcifer says what's agreed, or nothing is ordered.
  const agreed = stated.agreed
  if (!agreed) return undefined
  order.set({ state: "placing", order: asked, displayName, quote: stated, key })
  try {
    const rented = await client.rent(asked, agreed, key)
    order.set({ state: "idle" })
    return rented
  } catch (error) {
    if (lost(error)) order.set({ state: "uncertain", order: asked, displayName, quote: stated, key, error })
    else order.set({ state: "refused", order: asked, displayName, error, reason: classifyRefusal(error) })
    return undefined
  }
}

export const dismiss = () => order.set({ state: "idle" })

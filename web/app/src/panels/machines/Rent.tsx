import { useQuery, useQueryClient } from "@tanstack/react-query"
import { Fragment, useEffect, useRef, useState } from "react"
import { Link, useNavigate, useSearchParams } from "react-router-dom"
import { rentalSkusQuery } from "../../api/queries"
import { useConnection } from "../../app/Connection"
import { useReloadHold } from "../../app/reload"
import { useTo } from "../../app/Shell"
import { ApiError } from "../../api/client"
import type { RentalSku } from "../../api/calcifer"
import { say } from "../../ui/notes"
import { useSignal } from "../../ui/signal"
import { Failure, Section } from "../common"
import { usd } from "../format"
import { dismiss, isHubUnavailable, order, place, quote, type RefusalKind } from "./order"
import { stableName } from "./words"

function refusalActionLabel(reason: RefusalKind): string {
  switch (reason) {
    case "price_rose":
      return "See the new price"
    case "stale_quote":
      return "Get a new price"
    case "hub_unavailable":
    case "other":
      return "Retry"
  }
}

const fieldKey = "cozy.ssh-key"

function readKey(): string {
  try {
    return localStorage.getItem(fieldKey) ?? ""
  } catch {
    return ""
  }
}

function saveKey(key: string) {
  try {
    if (key) localStorage.setItem(fieldKey, key)
    else localStorage.removeItem(fieldKey)
  } catch {
    // A convenience only.
  }
}

/** Its price is what we charge for its GPUs an hour. Nothing about its disk or traffic is a renter's. */
function Sku({ sku, disabled, chosen, onPick }: { sku: RentalSku; disabled: boolean; chosen?: number; onPick: (sku: RentalSku, gpus: number) => void }) {
  const [gpus, setGpus] = useState(chosen ?? sku.widths[0]?.accelerator_count ?? 1)
  const row = useRef<HTMLLIElement>(null)
  useEffect(() => {
    if (chosen !== undefined) row.current?.scrollIntoView({ block: "nearest" })
  }, [chosen])
  const width = sku.widths.find((candidate) => candidate.accelerator_count === gpus) ?? sku.widths[0]
  if (!width) return null
  const cpu = !sku.vram_gb
  return (
    <li ref={row} className={`sku ${chosen !== undefined ? "chosen" : ""}`} aria-current={chosen !== undefined || undefined}>
      <b>{sku.name}</b>
      <small>
        {cpu ? `${width.vcpu_count ?? "?"} vCPU, no GPU` : `${sku.accelerator_model} · ${sku.vram_gb}GB`}
      </small>
      <span className="sp" />
      {sku.widths.length > 1 && (
        <select className="field" aria-label={`GPUs for ${sku.name}`} value={gpus} onChange={(event) => setGpus(Number(event.target.value))}>
          {sku.widths.map((choice) => (
            <option key={choice.accelerator_count} value={choice.accelerator_count}>
              {choice.accelerator_count}×
            </option>
          ))}
        </select>
      )}
      <span className="price">{usd(width.price_usd_micros_per_hour)}/h</span>
      <button type="button" className="tb" disabled={disabled} onClick={() => onPick(sku, gpus)}>
        Rent
      </button>
    </li>
  )
}

/** What the order is, and the one click on its stated price. It never rents by itself, and a dearer price rents nothing. */
function Order() {
  const { client } = useConnection()
  const queries = useQueryClient()
  const navigate = useNavigate()
  const to = useTo()
  const now = useSignal(order)
  const here = useRef<HTMLDivElement>(null)
  const shown = now.state !== "idle"
  useReloadHold(shown)
  useEffect(() => {
    if (shown) here.current?.scrollIntoView({ block: "nearest" })
  }, [shown])

  const go = async () => {
    const rented = await place(client)
    if (!rented) return
    if (rented.replay) say("You already placed this order. Showing it now.")
    void queries.invalidateQueries({ queryKey: ["machines"] })
    navigate(to(`machines/${encodeURIComponent(stableName(rented.machine))}`))
  }

  if (now.state === "idle") return null
  const line = (held: { sku: string; gpus?: number | null }, price: number) => `${held.gpus ?? 1}× ${held.sku.toUpperCase()} at ${usd(price)}/h`
  return (
    <div className="order" aria-live="polite" ref={here}>
      {now.state === "quoting" && <p className="muted">Getting the price for {now.order.gpus ?? 1}× {now.order.sku}…</p>}
      {now.state === "quoted" && (
        <>
          {now.quote.warnings?.map((warning) => (
            <p className="warn" key={warning}>
              {warning}
            </p>
          ))}
          <p>You pay for it until you end it. It also ends by itself after 15 minutes idle.</p>
          {!now.quote.agreed && <p className="warn">Cozy didn't confirm this price, so you can't rent it from here.</p>}
          <div className="row">
            <button type="button" className="tb primary" disabled={!now.quote.agreed} onClick={() => void go()}>
              Rent {line(now.order, now.quote.usd_micros_per_hour)}
            </button>
            <button type="button" className="tb" onClick={dismiss}>
              Not now
            </button>
          </div>
        </>
      )}
      {now.state === "placing" && <p>Renting {line(now.order, now.quote.usd_micros_per_hour)}…</p>}
      {now.state === "uncertain" && (
        <>
          {isHubUnavailable(now.error) ? (
            <div className="failure" role="alert">
              <span>TensorHub is temporarily unavailable, so the order may have gone through.</span>
              {now.error instanceof ApiError && now.error.body.remedy && <span className="remedy">{now.error.body.remedy}</span>}
            </div>
          ) : (
            <Failure error={now.error} lead="No answer came back, so the order may have gone through" />
          )}
          <p>If it did, it's in the list above. Retrying won't rent a second one.</p>
          <div className="row">
            <button type="button" className="tb" onClick={() => void go()}>
              Retry
            </button>
            <button type="button" className="tb" onClick={dismiss}>
              Not now
            </button>
          </div>
        </>
      )}
      {now.state === "refused" && (
        <>
          {now.reason === "hub_unavailable" ? (
            <div className="failure" role="alert">
              <span>TensorHub is temporarily unavailable. Nothing was rented — please try again in a moment.</span>
            </div>
          ) : (
            <Failure error={now.error} lead={now.reason === "price_rose" ? "The price went up, so nothing was rented" : "Nothing was rented"} />
          )}
          <div className="row">
            <button type="button" className="tb" onClick={() => void quote(client, now.order)}>
              {refusalActionLabel(now.reason)}
            </button>
            <button type="button" className="tb" onClick={dismiss}>
              Not now
            </button>
          </div>
        </>
      )}
    </div>
  )
}

/** The SKU list. Rent is one click on a stated price from the quote. */
export function Rent({ signedIn }: { signedIn: boolean }) {
  const { client } = useConnection()
  const to = useTo()
  const now = useSignal(order)
  useReloadHold(now.state !== "idle")
  const [sshKey, setSshKey] = useState(readKey)
  const { data: skus, error, refetch, isFetching } = useQuery({ ...rentalSkusQuery(client), enabled: signedIn, staleTime: 0, refetchOnMount: "always" })
  const asking = now.state === "placing" || now.state === "uncertain" || now.state === "quoting"
  const key = sshKey.trim()
  const badKey = key.includes("PRIVATE KEY") || /[\r\n]/.test(key)
  // A render asked for this one: it's chosen, and signed in its price is asked, which rents nothing.
  const [search] = useSearchParams()
  const wanted = search.get("rent")
  const wantedGpus = Number(search.get("gpus")) || 1
  const chosen = skus?.find((sku) => sku.name === wanted)

  const pick = (sku: RentalSku, gpus: number) => {
    saveKey(badKey ? "" : key)
    // As the CLI: one GPU, or none on the CPU product, is what naming no count asks for.
    void quote(client, { sku: sku.name, gpus: gpus > 1 ? gpus : undefined, ssh_key: key && !badKey ? key : undefined })
  }
  // biome-ignore lint/correctness/useExhaustiveDependencies: once for each one a render asks for
  useEffect(() => {
    if (chosen && signedIn && !asking) pick(chosen, wantedGpus)
  }, [chosen?.name, wantedGpus, signedIn])

  if (!signedIn) {
    return (
      <Section title="Rent a machine">
        <p className="muted">Sign in to rent a GPU.</p>
        <div className="row">
          <Link className="tb primary" to={to("account")}>
            Sign in
          </Link>
        </div>
      </Section>
    )
  }

  return (
    <Section title="Rent a machine">
      {error && isHubUnavailable(error) ? (
        <div className="failure" role="alert">
          <span>TensorHub is temporarily unavailable. Couldn't load machines for rent — please try again in a moment.</span>
          <div className="row">
            <button type="button" className="tb" disabled={isFetching} onClick={() => void refetch()}>
              Retry
            </button>
          </div>
        </div>
      ) : (
        <Failure error={error} lead="Couldn't get the machines for rent from the Hub" />
      )}
      <ul className="rows">
        {skus?.map((sku) => (
          <Fragment key={sku.name}>
            <Sku sku={sku} disabled={asking} chosen={sku === chosen ? wantedGpus : undefined} onPick={pick} />
            {now.state !== "idle" && now.order.sku === sku.name && (
              <li className="order-row">
                <Order />
              </li>
            )}
          </Fragment>
        ))}
      </ul>
      {skus && !skus.length && <p className="muted">The Hub has no machines for rent right now.</p>}
      <details className="sect">
        <summary>SSH access</summary>
        <input
          className="field wide"
          aria-label="SSH public key"
          placeholder="ssh-ed25519 AAAA… (the line in your .pub file)"
          spellCheck={false}
          value={sshKey}
          onChange={(event) => setSshKey(event.target.value)}
        />
        {badKey && <p className="warn">That isn't a single public key line, so it won't be sent.</p>}
      </details>
    </Section>
  )
}

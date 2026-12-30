import "@openrails/auth-ui/styles.css"
import { AuthUiProvider, ContactSignIn } from "@openrails/auth-ui"
import { AuthProvider } from "@openrails/auth-ui/react"
import { useQuery, useQueryClient } from "@tanstack/react-query"
import { useState } from "react"
import { Navigate } from "react-router-dom"
import { useConnection } from "../app/Connection"
import { useReloadHold } from "../app/reload"
import { useTo } from "../app/Shell"
import type { Account as Who, Code, OrgClaim } from "../api/calcifer"
import { Copyable } from "../ui/Copyable"
import { here } from "../ui/inPlace"
import { useSignal } from "../ui/signal"
import { theme } from "../ui/theme"
import { Confirm, Failure, KV, Section, useAsk, useNow } from "./common"
import { DrawerFrame } from "./Drawer"
import { usd } from "./format"
import { appearance, messages, signInClient } from "./signin"

/** What's emailed goes out, and comes back once. Nothing here stays in the browser. Asked too soon with no code out, it counts
 *  the Hub's wait down, and asking again waits for it. */
function CodeEntry({ sent, onDone, onAgain }: { sent: Code; onDone: (code: string) => Promise<void>; onAgain: () => void }) {
  const ask = useAsk()
  const [code, setCode] = useState("")
  const [until] = useState(() => Date.now() + (sent.retry_after_s ?? 0) * 1000)
  const left = sent.id == null ? Math.max(0, Math.ceil((until - Date.now()) / 1000)) : 0
  useNow(left > 0)
  useReloadHold(true)
  return (
    <form
      className="stack"
      onSubmit={(event) => {
        event.preventDefault()
        void ask.run(() => onDone(code.trim()))
      }}
    >
      <p className="muted">
        {sent.id != null ? `We sent a code to ${sent.email}.` : left > 0 ? `You can ask for a new code for ${sent.email} in ${left}s.` : `You can ask for a new code for ${sent.email} now.`}
      </p>
      <label>
        Code
        <input className="field" autoFocus autoComplete="one-time-code" spellCheck={false} value={code} onChange={(event) => setCode(event.target.value)} />
      </label>
      <div className="row end">
        <button type="button" className="tb" onClick={onAgain} disabled={left > 0}>
          {left > 0 ? `Ask again in ${left}s` : "Start over"}
        </button>
        <button type="submit" className="tb primary" disabled={ask.busy || !code.trim() || sent.id == null}>
          Continue
        </button>
      </div>
      <Failure error={ask.error} lead="That code didn't work" plain />
    </form>
  )
}

/** AuthKit's own form, for signing in and signing up alike: a new email makes the account, which then needs a name. */
function SignIn({ onSignedIn, keyRefused, keyRefusedReason }: { onSignedIn: () => void; keyRefused: boolean; keyRefusedReason?: string | null }) {
  const { client } = useConnection()
  const [otpActive, setOtpActive] = useState(false)
  const [auth] = useState(() => signInClient(client, setOtpActive))
  const now = useSignal(theme)
  useReloadHold(otpActive)
  return (
    <>
      {keyRefused && (
        <p className="warn">
          {keyRefusedReason ?? "This computer was signed out from another computer, so the Hub no longer accepts its key. Sign in again."}
        </p>
      )}
      <AuthProvider client={auth} autoStart={false}>
        <AuthUiProvider appearance={appearance(now)} messages={messages}>
          <ContactSignIn hideProviders onSignedIn={onSignedIn} />
        </AuthUiProvider>
      </AuthProvider>
    </>
  )
}

function NameAccount({ onNamed }: { onNamed: () => void }) {
  const { client, queries } = useConnection()
  const naming = useAsk()
  const [name, setName] = useState("")
  useReloadHold(name !== "" || naming.busy)
  return (
    <form
      className="stack"
      onSubmit={(event) => {
        event.preventDefault()
        void naming.run(async () => {
          queries.setQueryData(["account"], await client.nameAccount(name.trim()))
          onNamed()
        })
      }}
    >
      <p className="muted">You're signed in. Now choose a name for your account: your packages and models are published under it.</p>
      <label>
        Name
        <input className="field" autoFocus spellCheck={false} value={name} onChange={(event) => setName(event.target.value)} />
      </label>
      <div className="row end">
        <button type="submit" className="tb primary" disabled={naming.busy || !name.trim()}>
          Save name
        </button>
      </div>
      <Failure error={naming.error} lead="Couldn't use that name" plain />
    </form>
  )
}

function Orgs({ who }: { who: Who }) {
  const { client } = useConnection()
  const ask = useAsk()
  const [org, setOrg] = useState("")
  const [claim, setClaim] = useState<OrgClaim | null>(null)
  return (
    <Section title="Orgs">
      {who.orgs.length ? <p>{who.orgs.join(", ")}</p> : <p className="muted">You don't have any orgs yet.</p>}
      <details className="sect">
        <summary>Claim an org</summary>
        <form
          className="row"
          onSubmit={(event) => {
            event.preventDefault()
            void ask.run(async () => setClaim(await client.claimOrg(org.trim())))
          }}
        >
          <input className="field" aria-label="Org name" placeholder="Org name" spellCheck={false} value={org} onChange={(event) => setOrg(event.target.value)} />
          <button type="submit" className="tb" disabled={ask.busy || !org.trim()}>
            Claim
          </button>
        </form>
        <Failure error={ask.error} lead="Couldn't claim the org" />
        {claim?.claimed && <p>{claim.org} is yours{claim.proven_by ? ` (verified through ${claim.proven_by})` : ""}.</p>}
        {claim && !claim.claimed && (
          <>
            <p className="muted">To show it's yours, post this code in one of these places, then click Claim again:</p>
            {claim.code && <Copyable text={claim.code} />}
            <ul className="rows">
              {claim.proofs.map((proof) => (
                <li className="heldrow" key={proof.handle}>
                  <span className="nm">{proof.handle}</span>
                  <small>
                    {proof.where} ({proof.checked})
                  </small>
                </li>
              ))}
            </ul>
          </>
        )}
      </details>
    </Section>
  )
}

/** Sign out here, or by an emailed code everywhere. */
function SignOut({ who, onDone }: { who: Who; onDone: () => void }) {
  const { client } = useConnection()
  const ask = useAsk()
  const [sent, setSent] = useState<Code | null>(null)
  if (sent) {
    return (
      <CodeEntry
        sent={sent}
        onAgain={() => setSent(null)}
        onDone={async (code) => {
          if (sent.id == null) return
          await client.proveCode(sent.id, code)
          onDone()
        }}
      />
    )
  }
  return (
    <div className="row">
      <Confirm
        label="Sign out"
        disabled={ask.busy}
        says={`Sign this computer out${who.email ? ` of ${who.email}` : ""}? The Hub revokes this computer's key, and Cozy deletes it here. Your rentals keep running and costing money until they end, and you can't rent or end one from this computer until you sign in again.`}
        yes="Sign out"
        onYes={() =>
          void ask.run(async () => {
            const out = await client.signOut()
            if (out.notes.length) here(out.notes.join(" "))
            onDone()
          })
        }
      />
      <Confirm
        label="Sign out everywhere"
        disabled={ask.busy}
        says="Sign every computer out of this account, including this one? We'll email you a code to confirm. Your rentals keep running and costing money until they end."
        yes="Email me the code"
        onYes={() => void ask.run(async () => setSent(await client.sendCode("sign_out_everywhere")))}
      />
      <Failure error={ask.error} lead="Couldn't sign out" />
    </div>
  )
}

/** Who, credit, sign in, sign out, and orgs. Absent entirely on a channel connection: a link can point the page at a fake pod, so no secret is entered there. */
export function Account() {
  const { client } = useConnection()
  const to = useTo()
  const queries = useQueryClient()
  const channel = client.transport.channel
  const { data: who, error } = useQuery({
    queryKey: ["account"],
    queryFn: ({ signal }) => client.account(signal),
    enabled: !channel,
  })

  if (channel) return <Navigate replace to={to()} />

  const changed = () => {
    for (const key of [
      "account",
      "status",
      "machines",
      "packages",
      "package",
      "tools-browse",
      "models",
      "model",
      "datasets",
      "dataset",
    ]) {
      void queries.invalidateQueries({ queryKey: [key] })
    }
  }

  const signedIn = who?.logged_in && who.account
  return (
    <DrawerFrame title="Account">
      <Failure error={error} lead="Couldn't get your account from the Hub" />
      {who && !who.logged_in && <SignIn keyRefused={Boolean(who.key_refused)} keyRefusedReason={who.key_refused_reason} onSignedIn={changed} />}
      {who?.logged_in && !who.account && <NameAccount onNamed={changed} />}
      {signedIn && (
        <>
          <KV
            rows={[
              ["Account", who.account],
              ["Email", who.email],
              ["Credit", who.billing === "unmetered" ? "Unmetered" : who.balance_usd_micros !== undefined && who.balance_usd_micros !== null ? usd(who.balance_usd_micros) : ""],
            ]}
          />
          {who.buy_credits && (
            <Section title="Buy credit">
              <a className="more" href={who.buy_credits} target="_blank" rel="noreferrer noopener">
                Buy credit on the Hub's page
              </a>
            </Section>
          )}
          <Orgs who={who} />
          <SignOut who={who} onDone={changed} />
        </>
      )}
    </DrawerFrame>
  )
}

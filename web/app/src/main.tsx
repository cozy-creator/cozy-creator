import "@cozy-creator/paper/paper.css"
import "./ui/tokens.css"
import "./ui/app.css"
import "./ui/paper.css"
import "./ui/theme"
import { QueryClientProvider } from "@tanstack/react-query"
import { domAnimation, LazyMotion, MotionConfig } from "framer-motion"
import { StrictMode, useEffect, useState } from "react"
import { createRoot } from "react-dom/client"
import { RouterProvider } from "react-router-dom"
import { type Boot, type Connection, ConnectionProvider, connect } from "./app/Connection"
import { theRouter } from "./app/routes"
import { keepFieldsOut } from "./ui/fields"
import { tabShown, useSignal } from "./ui/signal"

keepFieldsOut(document.body)

/** Only one `connect()` runs at a time so rapid visibility toggles never spawn duplicate connections. */
let connecting: Promise<Boot> | null = null
function connectOnce(): Promise<Boot> {
  if (!connecting) {
    connecting = connect().finally(() => { connecting = null })
  }
  return connecting
}

/** Asks Calcifer who it is. Runs once, outside React. */
const booted: Promise<Boot> = connectOnce()
/** Warm Pixi and WebGL in parallel once `/v1/status` is already in flight (cl-1399 WL-1, WL-9). */
void import("./canvas/board/Stage")

/** Calcifer won't answer this page: it isn't Calcifer's own, or not its user's. One state, drawn where the page was, and nothing of a
 *  project in it (cl-980). */
function NoSession() {
  return (
    <main className="gate">
      <h1>No project open here</h1>
      <p>Cozy only opens its own page, and only for the user account on this computer that it runs under. Open Cozy again from that account.</p>
    </main>
  )
}

/** Asked again every few seconds while the tab is in view: the page opens by itself once Calcifer answers. */
function Unreachable() {
  return (
    <main className="gate">
      <h1>Cozy isn't responding</h1>
      <p>This page opens by itself as soon as Cozy is back. If it doesn't come back, start Cozy again on this computer.</p>
    </main>
  )
}

function Connected({ connection }: { connection: Connection }) {
  const signedOut = useSignal(connection.signedOut)
  const health = useSignal(connection.stream.health)
  if (signedOut || health.state === "signed_out") return <NoSession />
  return (
    <ConnectionProvider value={connection}>
      <QueryClientProvider client={connection.queries}>
        <RouterProvider router={theRouter()} />
      </QueryClientProvider>
    </ConnectionProvider>
  )
}

const ASK_AGAIN_MS = 2000

function App() {
  const [state, setState] = useState<Boot | null>(null)
  useEffect(() => {
    void booted.then(setState)
  }, [])
  const inView = useSignal(tabShown)
  useEffect(() => {
    if (!state || !("failed" in state) || state.failed !== "unreachable" || !inView) return
    let live = true
    const again = setTimeout(() => void connectOnce().then((next) => { if (live) setState(next) }), ASK_AGAIN_MS)
    return () => {
      live = false
      clearTimeout(again)
    }
  }, [state, inView])
  if (!state) return <main className="gate">Connecting…</main>
  if ("connection" in state) return <Connected connection={state.connection} />
  return state.failed === "signed_out" ? <NoSession /> : <Unreachable />
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <LazyMotion features={domAnimation} strict>
      <MotionConfig reducedMotion="user">
        <App />
      </MotionConfig>
    </LazyMotion>
  </StrictMode>,
)

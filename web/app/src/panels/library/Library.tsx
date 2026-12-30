import type { ReactNode } from "react"
import { Link, useSearchParams } from "react-router-dom"
import { useConnection } from "../../app/Connection"
import { useTo } from "../../app/Shell"
import { useSignedIn } from "../common"
import { DrawerFrame } from "../Drawer"

/** The wide drawer's frame, Models: those installed, more to install, and LoRAs and checkpoints. */
export function LibraryFrame({ on, title, back, children }: { on: "packages" | "models" | "datasets"; title?: string; back?: string; children: ReactNode }) {
  const to = useTo()
  const [params] = useSearchParams()
  const browsing = params.get("tab") === "browse"
  return (
    <DrawerFrame title={title ?? "Models"} back={back}>
      <div className="row tabs">
        <Link className={`tab ${on === "packages" && !browsing ? "on" : ""}`} to={to("packages")}>
          Installed
        </Link>
        <Link className={`tab ${browsing ? "on" : ""}`} to={`${to("packages")}?tab=browse`}>
          More models
        </Link>
        <Link className={`tab ${on === "models" ? "on" : ""}`} to={to("models")}>
          LoRAs and checkpoints
        </Link>
        <Link className={`tab ${on === "datasets" ? "on" : ""}`} to={to("datasets")}>
          Datasets
        </Link>
      </div>
      {children}
    </DrawerFrame>
  )
}

/** Over a list from the Hub, while nobody is signed in: what it leaves out. */
export function SeesPublic() {
  const { client } = useConnection()
  const to = useTo()
  const signedIn = useSignedIn()
  if (signedIn || client.transport.channel) return null
  return (
    <p className="muted">
      <Link className="more" to={to("account")}>
        Sign in
      </Link>{" "}
      to see your private ones too.
    </p>
  )
}

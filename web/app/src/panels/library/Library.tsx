import type { ReactNode } from "react"
import { Link } from "react-router-dom"
import { useConnection } from "../../app/Connection"
import { useTo } from "../../app/Shell"
import { useSignedIn } from "../common"
import { DrawerFrame } from "../Drawer"

/** The wide drawer's frame, Installations (Paul, 11-16): Packages, Models, and Datasets. */
export function LibraryFrame({ on, title, back, children }: { on: "packages" | "models" | "datasets"; title?: string; back?: string; children: ReactNode }) {
  const to = useTo()
  return (
    <DrawerFrame title={title ?? "Installations"} back={back}>
      <div className="row tabs">
        <Link className={`tab ${on === "packages" ? "on" : ""}`} to={to("packages")}>
          Packages
        </Link>
        <Link className={`tab ${on === "models" ? "on" : ""}`} to={to("models")}>
          Models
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

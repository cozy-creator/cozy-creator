import type { ReactNode } from "react"
import { Link } from "react-router-dom"
import { useConnection } from "../../app/Connection"
import { useTo } from "../../app/Shell"
import { useSignedIn } from "../common"
import { DrawerFrame } from "../Drawer"

/** The wide drawer's frame, Installations (Paul, 11-16): Packages, Models, and Datasets, and what signing in would add here. */
export function LibraryFrame({ on, title, back, children }: { on: "packages" | "models" | "datasets"; title?: string; back?: string; children: ReactNode }) {
  const { client } = useConnection()
  const to = useTo()
  const signedIn = useSignedIn()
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
      {!signedIn && !client.transport.channel && (
        <p className="muted">
          You're seeing public items only.{" "}
          <Link className="more" to={to("account")}>
            Sign in
          </Link>{" "}
          to see your private ones too, and to publish, yank or delete.
        </p>
      )}
      {children}
    </DrawerFrame>
  )
}

import { useState } from "react"
import type { Operation } from "../../api/calcifer"
import { stopMoving } from "../../api/moving"
import { useConnection } from "../../app/Connection"
import { here } from "../../ui/inPlace"
import { operationName } from "./activity"

/** Stops an operation that no run waits for: a file this page sends, or what Calcifer does. */
export function Stop({ operation }: { operation: Operation }) {
  const { client } = useConnection()
  const [asked, setAsked] = useState(false)
  if (!operation.stops) return null
  const name = operationName(operation)
  return (
    <button
      type="button"
      className="row-cancel"
      aria-label={`Cancel ${name}`}
      title={`Cancel ${name}`}
      disabled={asked}
      onClick={(event) => {
        event.preventDefault()
        event.stopPropagation()
        if (stopMoving(operation.id)) return
        setAsked(true)
        client.stopOperation(operation.id).catch((error: unknown) => {
          setAsked(false)
          here(name, error)
        })
      }}
    >
      ×
    </button>
  )
}

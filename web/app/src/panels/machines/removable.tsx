import { type ReactNode, useState } from "react"
import type { Removable } from "../../api/calcifer"
import { ApiError } from "../../api/client"
import { useConnection } from "../../app/Connection"
import { Failure } from "../common"
import { ago, shown } from "../format"

/** The models shown before the rest is asked for. */
const FEW = 3

/** Those of `held` still on `machine`, and their rows, each with a button that removes it there. */
export function useRemovable(machine: string, held: Removable[] = []): { models: Removable[]; rows: ReactNode } {
  const { client } = useConnection()
  const [all, setAll] = useState(false)
  const [removing, setRemoving] = useState<string | null>(null)
  const [gone, setGone] = useState<string[]>([])
  const [error, setError] = useState<unknown>(null)
  const [used, setUsed] = useState<string | null>(null)
  const models = held.filter((model) => !gone.includes(model.repository))
  const few = all ? models : models.slice(0, FEW)
  const remove = async (model: string) => {
    setRemoving(model)
    setError(null)
    setUsed(null)
    try {
      await client.removeModel(machine, model)
      setGone((gone) => [...gone, model])
    } catch (error) {
      if (error instanceof ApiError && error.body.cause === "model_in_use") setUsed(model)
      else setError(error)
    }
    setRemoving(null)
  }
  const rows = models.length > 0 && (
    <div>
      <Failure error={error} lead="Couldn't remove it" />
      <ul className="rows held">
        {few.map((model) => (
          <li className="heldrow" key={model.repository} data-model={model.repository}>
            <span className="nm" title={shown(model.repository)}>
              {model.label}
            </span>
            {used === model.repository ? (
              <span className="what ood" role="alert">
                in use, try again later
              </span>
            ) : (
              <span className="what">{model.used_ms ? `used ${ago(Date.now() - model.used_ms)}` : ""}</span>
            )}
            <span className="size">{model.size}</span>
            <button type="button" className="tb canvas-control" disabled={removing !== null} onClick={() => void remove(model.repository)}>
              {removing === model.repository ? "Removing…" : "Remove"}
            </button>
          </li>
        ))}
      </ul>
      {models.length > few.length && (
        <button type="button" className="act canvas-control" onClick={() => setAll(true)}>
          {models.length - few.length} more
        </button>
      )}
    </div>
  )
  return { models, rows }
}

import { useEffect, useRef } from "react"
import { useNavigate } from "react-router-dom"
import type { Machine, Operation } from "../../api/calcifer"
import { useTo } from "../../app/project"
import { happened, type Place } from "../../ui/notes"
import { operationName } from "./activity"
import { untold } from "./removals"
import { stableName } from "./words"

/** The downloads of `was` that `now` has whole: one that failed or was canceled is gone from its line just the same. */
export const arrived = (was: Machine, now: Machine): Operation[] =>
  (was.status?.activity ?? []).filter((one) =>
    one.kind === "download" && !now.status?.activity?.some((going) => going.id === one.id) &&
    now.status?.models.some((model) => model.repository === one.subject && model.checkpoints.some((held) => (!one.lane || held.lane === one.lane) && held.complete !== false)))

/** What a rental did by itself since `was`: up, or ended without anybody here having ended it. */
export function turned(was: Machine, now: Machine | undefined): "ready" | "ended" | null {
  if (was.kind !== "rental") return null
  if (was.state === "booting" && now?.state === "ready") return "ready"
  return (was.state === "booting" || was.state === "ready") && now?.state === "ended" ? "ended" : null
}

/** What the machines did by themselves, told as it happens. A download that a render waits for isn't: its render is. */
export function useMachinesTold(machines: Machine[] | undefined) {
  const navigate = useNavigate()
  const to = useTo()
  const before = useRef<Map<string, Machine> | null>(null)
  useEffect(() => {
    if (!machines) return
    const at = (machine: Machine): Place => {
      const path = `machines/${encodeURIComponent(stableName(machine))}`
      return { name: () => machine.name, isOpen: () => location.pathname.endsWith(`/${path}`), open: () => navigate(to(path)) }
    }
    const was = before.current
    before.current = new Map(machines.map((machine) => [stableName(machine), machine]))
    for (const machine of machines) {
      for (const one of untold(machine, localStorage)) happened({ what: "removed", model: operationName(one), at: at(machine) })
      const old = was?.get(stableName(machine))
      if (!old) continue
      const now = turned(old, machine)
      if (now) happened({ what: now, at: at(machine) })
      for (const one of arrived(old, machine)) if (!one.unnamed && !one.project) happened({ what: "downloaded", model: operationName(one), at: at(machine) })
    }
  }, [machines, navigate, to])
}

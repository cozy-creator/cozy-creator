import { useEffect, useRef } from "react"
import { useNavigate } from "react-router-dom"
import type { Machine, MachineList, Operation } from "../../api/calcifer"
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

/** Those that were ended on this page, by id: whoever did that knows. */
export const endedHere = new Set<string>()

/** The rentals up since `was`, and those that are gone, or going, without anybody here having ended them. A signed-out Hub's are only out of sight. */
export function turned(was: readonly Machine[], now: Pick<MachineList, "machines" | "signed_out">): { up: Machine[]; ended: Machine[] } {
  const by = new Map(now.machines.map((machine) => [stableName(machine), machine]))
  const rentals = was.filter((machine) => machine.kind === "rental" && !machine.placeholder && machine.state !== "ended")
  return {
    up: rentals.flatMap((old) => (old.state === "booting" && by.get(stableName(old))?.state === "ready" ? (by.get(stableName(old)) ?? []) : [])),
    ended: rentals.filter((old) => {
      const id = stableName(old), held = by.get(id)
      return (!held || held.state === "ended") && !endedHere.has(id) && !now.signed_out.includes(old.hub ?? "")
    }),
  }
}

/** What the machines did by themselves, told as it happens. A download that a render waits for isn't: its render is. */
export function useMachinesTold(list: MachineList | undefined) {
  const navigate = useNavigate()
  const to = useTo()
  const before = useRef<readonly Machine[]>([])
  useEffect(() => {
    if (!list) return
    const at = (machine: Machine, gone = false): Place => {
      const path = `machines/${encodeURIComponent(stableName(machine))}`
      return { name: () => machine.name, isOpen: () => location.pathname.endsWith(`/${path}`), open: () => navigate(to(gone ? "machines" : path)) }
    }
    const was = before.current
    before.current = list.machines
    const { up, ended } = turned(was, list)
    for (const machine of up) happened({ what: "ready", at: at(machine) })
    for (const machine of ended) happened({ what: "ended", why: machine.reason ? `${machine.name} has ended: ${machine.reason}` : undefined, at: at(machine, true) })
    for (const machine of list.machines) {
      for (const one of untold(machine, localStorage)) happened({ what: "removed", model: operationName(one), at: at(machine) })
      const old = was.find((held) => stableName(held) === stableName(machine))
      for (const one of old ? arrived(old, machine) : []) if (!one.unnamed && !one.project) happened({ what: "downloaded", model: operationName(one), at: at(machine) })
    }
  }, [list, navigate, to])
}

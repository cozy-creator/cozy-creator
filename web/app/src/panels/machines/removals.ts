import type { Machine, MachineStatus, Operation } from "../../api/calcifer"
import type { Client } from "../../api/client"
import { here } from "../../ui/inPlace"
import { operationName } from "./activity"

const TOLD = "cozy.removals-told."

/** What `machine` removed by itself to make room since this browser last told of it, oldest first; told from here on, in one tab. */
export function untold(machine: Machine, kept: Pick<Storage, "getItem" | "setItem">): Operation[] {
  const told = Number(kept.getItem(TOLD + machine.name) ?? 0)
  const removed = (machine.status?.finished ?? []).filter((one) => one.kind === "remove" && (one.ended_at_ms ?? 0) > told)
  if (removed.length) kept.setItem(TOLD + machine.name, String(Math.max(...removed.map((one) => one.ended_at_ms ?? 0))))
  return removed.reverse()
}

/** What was removed on the machine of `status` and isn't there again, nor on its way. */
export const stillGone = (status?: MachineStatus) =>
  (status?.finished ?? []).filter(
    (one) =>
      one.kind === "remove" &&
      !status?.activity?.some((going) => going.subject === one.subject) &&
      !status?.models.some((model) => model.repository === one.subject && model.checkpoints.some((held) => held.lane === one.lane && held.complete !== false)),
  )

/** What `status`'s machine cleared by itself, if that was much or took long. */
export const cleared = (status?: MachineStatus) => (status?.finished ?? []).filter((one) => one.kind === "clear")

/** Removed model `operation` comes back to `machine`: the lane that went, of the release it was. */
export async function fetchAgain(client: Client, machine: string, operation: Operation) {
  const model = operation.release ? `${operation.subject}@${operation.release}` : operation.subject
  try {
    await client.job("cozy/model_download", { model, lane: operation.lane || undefined, on: [machine] }, `again-${crypto.randomUUID()}`)
  } catch (error) {
    here(`Couldn't download ${operationName(operation)}`, error)
  }
}

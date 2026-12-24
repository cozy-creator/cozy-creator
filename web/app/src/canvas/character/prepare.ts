import type { Run } from "../../api/calcifer"
import type { ProjectRun } from "../../api/client"
import type { Connection } from "../../app/Connection"
import type { CanvasStore } from "../CanvasStore"
import type { Character, CharacterTake, Look } from "./model"
import { rawPin } from "./references"

type Status = (message: string) => void

// A run can finish before the page subscribes, or while its event stream is
// reconnecting. Catch up after subscribing and on resync without holding the
// browser's one cross-tab log slot for an entire preparation.
async function waitForRun(
  { client, stream }: Connection, address: ProjectRun, id: string,
  signal: AbortSignal, status: Status, task: string,
) {
  signal.throwIfAborted()
  await new Promise<void>((resolve, reject) => {
    const stop = new AbortController()
    const close = () => {
      stop.abort()
      unsubscribe()
      unwatch()
      signal.removeEventListener("abort", abort)
    }
    const abort = () => { close(); reject(signal.reason) }
    const inspect = (run: Run) => {
      if (stop.signal.aborted || run.id !== id) return
      if (run.status === "queued" || run.status === "in_progress") {
        if (run.progress?.stage) status(task + " · " + run.progress.stage)
      } else if (run.status === "completed" && run.output.some((o) => !o.checkpoint && !o.stays && !o.url && !o.export_error)) {
        // A completed remote computation can still owe the project an output.
        // The next step can only resolve its digest after local export (OutputItem::owed).
        status(task + " · saving to project")
      } else {
        close()
        resolve()
      }
    }
    const refresh = () => {
      void client.run(address, stop.signal).then(inspect, (err) => {
        if (!stop.signal.aborted && stream.health.get().state === "live") { close(); reject(err) }
      })
    }
    const unsubscribe = stream.subscribe((event) => {
      if (event.type === "run.updated") inspect(event.run)
      if (event.type === "resync") refresh()
    })
    const unwatch = stream.health.subscribe(() => {
      if (stream.health.get().state === "live") refresh()
      if (stream.health.get().state === "signed_out") { close(); reject(new Error("Sign in to resume.")) }
    })
    signal.addEventListener("abort", abort, { once: true })
    refresh()
  })
}

// Exactly one public package invocation per take. The worker owns the model
// calls, input validation, native crops and description of the base Look.
export async function prepareCharacter(
  store: CanvasStore, name: string, character: Character, look: Look,
  status: Status, signal: AbortSignal, connection: Connection,
): Promise<CharacterTake> {
  const project = store.projectId
  const on = store.ports.machines()
  if (!project || !on.length) {
    store.ports.askMachine()
    throw new Error("Choose a render machine to prepare this Look.")
  }
  const parent = character.looks.find((item) => item.id === look.sourceLookId)
  const base = parent?.takes.find((take) => take.id === (look.fromTakeId ?? parent.approved))
  const edit = look.id !== "default"
  if (edit && !base) throw new Error("Approve a source Look first.")
  const sources = edit ? base?.sources : character.raws.map((raw, i) => {
    const pin = rawPin(store, name, raw, character.rawPins?.[i])
    if (!pin) throw new Error("Choose a saved image of one person. Check " + raw)
    return pin.sha256
  })
  const task = edit ? "Generating " + look.name : "Preparing Character"
  const target = edit ? "_/character/look" : "_/character/prepare"
  const input = edit && base
    ? { body: base.body, face: base.identity ?? base.face, instruction: look.prompt.trim() }
    : { images: sources }
  const { client } = connection
  signal.throwIfAborted()
  status(task)
  const { run } = await client.submit(project, { on, input, target, no_enhance: true }, crypto.randomUUID())
  const address = { project, run: run.id }
  const cancel = () => { void client.cancelRun(address).catch(() => {}) }
  signal.addEventListener("abort", cancel, { once: true })
  if (signal.aborted) cancel()
  try {
    await waitForRun(connection, address, run.id, signal, status, task)
    signal.throwIfAborted()
    const done = await client.runFull(address, signal)
    if (done.status !== "completed") throw new Error(done.reason?.message || task + " · " + done.status)
    const sheet = (key: string) => {
      const item = done.output.find((out) => out.name === key && out.media_type.startsWith("image/"))
      if (!item?.sha256 || !item.url) throw new Error(item?.export_error || "Missing " + key + " output.")
      return item.sha256
    }
    const result = done.result
    const generated = result && typeof result === "object" && "description" in result &&
      typeof result.description === "string" ? result.description : ""
    return {
      id: crypto.randomUUID(), prompt: look.prompt, sources, runIds: [run.id],
      body: sheet(edit ? "image" : "body"), face: edit && base ? base.face : sheet("face"),
      identity: edit && base ? base.identity : sheet("identity"),
      description: edit ? look.prompt.trim() : generated,
    }
  } finally {
    signal.removeEventListener("abort", cancel)
  }
}

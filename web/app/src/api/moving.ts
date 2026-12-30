import type { Operation } from "./calcifer"
import { signal } from "../ui/signal"

/** The files this page is sending to Calcifer (cl-1761) and the films it saves, as rows of this computer's queue. Only the page knows of them: it does
 *  that, and they end with it. */
export const moving = signal<readonly Operation[]>([])

const stops = new Map<string, () => void>()
let next = 0

const TOLD_MS = 250

/** Stops `id` if this page does it. */
export function stopMoving(id: string): boolean {
  const stop = stops.get(id)
  stop?.()
  return Boolean(stop)
}

/** An upload its person took back: nothing went wrong. */
export const tookBack = (error: unknown) => error instanceof DOMException && error.name === "AbortError"

const put = (id: string, change: Partial<Operation>) => moving.set(moving.get().map((row) => (row.id === id ? { ...row, ...change } : row)))

/** How far the file is: read, which names it, then sent; `done` is a share of it. */
export type Told = (stage: "reading" | "sending", done: number) => void

/** `work` with a row of its own while it lasts. Stopped there, it ends as when `signal` stops it. */
async function inQueue<T>(row: Partial<Operation> & Pick<Operation, "kind" | "subject">, project: string | null | undefined, signal: AbortSignal | undefined, work: (signal: AbortSignal, id: string) => Promise<T>): Promise<T> {
  const stop = new AbortController()
  const id = `page ${++next}`
  stops.set(id, () => stop.abort())
  moving.set([...moving.get(), {
    display_label: row.subject, bytes_done: 0, bytes_total: 0, bytes_here: 0, started_at_ms: Date.now(), stops: true, runs: [], names: [],
    ...row, id, ...(project ? { project } : {}),
  }])
  try {
    return await work(signal ? AbortSignal.any([signal, stop.signal]) : stop.signal, id)
  } finally {
    stops.delete(id)
    moving.set(moving.get().filter((held) => held.id !== id))
  }
}

/** A film being exported, from the press to its file. */
export const exporting = <T>(film: string, project: string | null | undefined, signal: AbortSignal, work: (signal: AbortSignal) => Promise<T>): Promise<T> =>
  inQueue({ kind: "edit", subject: film, stage: "exporting" }, project, signal, work)

/** `work` on `file` with its row while it lasts. Stopped there, it ends as when `signal` stops it. */
export function listed<T>(file: File, project: string | null | undefined, signal: AbortSignal, work: (signal: AbortSignal, told: Told) => Promise<T>): Promise<T> {
  return inQueue({ kind: "import", subject: file.name, stage: "waiting", bytes_total: file.size }, project, signal, (signal, id) => {
    let began = { stage: "", at: 0 }
    let said = 0
    const told: Told = (stage, done) => {
      const now = performance.now()
      const turned = stage !== began.stage
      if (turned) began = { stage, at: now }
      if (!turned && done < 1 && now - said < TOLD_MS) return
      said = now
      const bytes_done = Math.round(done * file.size)
      const seconds = (now - began.at) / 1000
      const rate = stage === "sending" && seconds >= 1 && bytes_done > 0 ? bytes_done / seconds : undefined
      put(id, { stage: stage === "reading" ? "reading the file" : "", bytes_done, bytes_per_s: rate, eta_s: rate ? Math.ceil((file.size - bytes_done) / rate) : undefined })
    }
    return work(signal, told)
  })
}

import type { Operation } from "./calcifer"
import { signal } from "../ui/signal"

/** The files this page is sending to Calcifer (cl-1761), as rows of this computer's queue. Only the page knows of them: it reads and sends
 *  them, and they end with it. */
export const moving = signal<readonly Operation[]>([])

const stops = new Map<string, () => void>()
let next = 0

const TOLD_MS = 250

/** Stops `id` if it's a file this page is sending. */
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

/** `work` on `file` with its row while it lasts. Stopped there, it ends as when `signal` stops it. */
export async function listed<T>(file: File, project: string | null | undefined, signal: AbortSignal, work: (signal: AbortSignal, told: Told) => Promise<T>): Promise<T> {
  const stop = new AbortController()
  const id = `page ${++next}`
  stops.set(id, () => stop.abort())
  const row: Operation = {
    id, kind: "import", subject: file.name, display_label: file.name, stage: "waiting", bytes_done: 0, bytes_total: file.size, bytes_here: 0, started_at_ms: Date.now(), stops: true, runs: [], names: [],
    ...(project ? { project } : {}),
  }
  moving.set([...moving.get(), row])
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
  try {
    return await work(AbortSignal.any([signal, stop.signal]), told)
  } finally {
    stops.delete(id)
    moving.set(moving.get().filter((held) => held.id !== id))
  }
}

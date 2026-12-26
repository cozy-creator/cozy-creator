import type { Transport } from "./transport"

const MOST_BYTES = 96 * 1024 * 1024
const LARGEST = 2 * 1024 * 1024

interface Kept { project: string; bytes: ArrayBuffer; type: string }

/** Longest unused first. */
const kept = new Map<string, Kept>()
let held = 0
let forgotten = 0

function drop(key: string) {
  held -= kept.get(key)?.bytes.byteLength ?? 0
  kept.delete(key)
}

/** `project`'s are let go, as it locks or closes; with none, everyone's. */
export function forgetPictures(project?: string) {
  forgotten++
  for (const [key, one] of [...kept]) if (project === undefined || one.project === project) drop(key)
}

/**
 * `project`'s picture at `path`, which names it by its hash; `null` while Calcifer is still making it (`202`), and refused, it throws. The small
 * ones it has had stay in this page's memory, so a tab or a list come back to draws them at once (cl-1594): as plain bytes,
 * never a kept `Blob` or a cached answer, which aren't the page's own memory.
 */
export async function pictureAt(transport: Pick<Transport, "fetch">, project: string, path: string, init?: RequestInit): Promise<Blob | null> {
  const has = kept.get(path)
  if (has) {
    kept.delete(path)
    kept.set(path, has)
    return new Blob([has.bytes], { type: has.type })
  }
  const asked = forgotten
  const response = await transport.fetch(path, init)
  if (!response.ok || response.status === 202) {
    void response.body?.cancel()
    if (response.status === 202) return null
    throw new Error("unavailable")
  }
  const bytes = await response.arrayBuffer()
  const type = response.headers.get("content-type") ?? ""
  if (asked === forgotten && bytes.byteLength <= LARGEST) {
    drop(path)
    kept.set(path, { project, bytes, type })
    held += bytes.byteLength
    for (const oldest of kept.keys()) {
      if (held <= MOST_BYTES) break
      drop(oldest)
    }
  }
  return new Blob([bytes], { type })
}

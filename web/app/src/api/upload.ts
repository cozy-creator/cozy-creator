import { uploadRanges, type ByteSource } from "../../../../sdk/ts/src/upload"
import type { Client } from "./client"
import { listed } from "./moving"
import type { Outbox } from "./outbox"

// Small enough that hashing a chunk fits between frames, on a page that may be panning.
const READ_BYTES = 2 * 1024 * 1024
const PART_BYTES = 8 * 1024 * 1024

/** Lets the page paint and take input. A message, not a timer: a hidden tab throttles timers to a crawl. */
function yieldToPage(): Promise<void> {
  return new Promise((done) => {
    const { port1, port2 } = new MessageChannel()
    port1.onmessage = () => {
      port1.close()
      done()
    }
    port2.postMessage(0)
  })
}

export async function hashFile(file: File, signal: AbortSignal, onDone: (done: number) => void): Promise<string> {
  const { createSHA256 } = await import("hash-wasm")
  const digest = await createSHA256()
  for (let at = 0; at < file.size; at += READ_BYTES) {
    signal.throwIfAborted()
    digest.update(new Uint8Array(await file.slice(at, at + READ_BYTES).arrayBuffer()))
    onDone(Math.min(1, (at + READ_BYTES) / file.size))
    await yieldToPage()
  }
  signal.throwIfAborted()
  return `sha256:${digest.digest("hex")}`
}

const BIG_BYTES = 64 * 1024 * 1024
const lines = { small: Promise.resolve() as Promise<unknown>, big: Promise.resolve() as Promise<unknown> }

/** Bytes move one file at a time, on one connection: the page has few to spare. A big file has a line of its own, so no picture waits behind one. */
export function inLine<T>(size: number, work: () => Promise<T>, signal: AbortSignal): Promise<T> {
  const line = size > BIG_BYTES ? "big" : "small"
  const run = () => {
    signal.throwIfAborted()
    return work()
  }
  const turn = lines[line].then(run)
  lines[line] = turn.catch(() => {})
  return raceAbort(turn, signal)
}

export function raceAbort<T>(work: Promise<T>, signal: AbortSignal): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(signal.reason)
    if (signal.aborted) onAbort()
    signal.addEventListener("abort", onAbort, { once: true })
    work.then(
      (value) => {
        signal.removeEventListener("abort", onAbort)
        resolve(value)
      },
      (error) => {
        signal.removeEventListener("abort", onAbort)
        reject(error)
      },
    )
  })
}

function browserFileSource(file: File): ByteSource {
  return {
    size: file.size,
    async slice(start: number, end: number): Promise<Uint8Array> {
      return new Uint8Array(await file.slice(start, end).arrayBuffer())
    },
  }
}

/**
 * Thin web wrapper around `sdk/ts`'s streaming `uploadRanges`: sends what Calcifer lacks of a
 * file, resumably, until it holds it whole (cl-1361, cl-1362).
 */
export async function sendFile(
  client: Client,
  file: File,
  digest: string,
  signal: AbortSignal,
  onDone: (done: number) => void,
  onAttempt: (attempt: number) => void,
  projectId?: string,
) {
  await uploadRanges({
    source: browserFileSource(file),
    partBytes: PART_BYTES,
    signal,
    held: () => client.held(digest, signal, onAttempt, projectId),
    put: async (chunk, offset, total) => {
      const part = new Blob([chunk as Uint8Array<ArrayBuffer>])
      const whole = await client.put(digest, part, offset, total, signal, onAttempt, projectId)
      return Boolean(whole)
    },
    onProgress: onDone,
  })
}

export type Moving = { stage: "reading" | "sending"; done: number }

/**
 * Hashes a file as it reads it, and sends it: its `sha256:`, held by Calcifer for a day.
 * In `outbox` when provided, so auto-reload never drops an upload in flight (cl-1361).
 */
export function moveBytes(
  client: Client,
  file: File,
  signal: AbortSignal,
  onMoving: (moving: Moving) => void,
  onAttempt: (attempt: number) => void,
  projectId?: string,
  outbox?: Outbox,
): Promise<string> {
  const moved = listed(file, projectId, signal, (signal, told) => inLine(file.size, async () => {
    const say = (stage: Moving["stage"], done: number) => {
      told(stage, done)
      onMoving({ stage, done })
    }
    say("reading", 0)
    let shown = 0
    const digest = await hashFile(file, signal, (done) => {
      if (done - shown < 0.01 && done < 1) return
      shown = done
      say("reading", done)
    })
    say("sending", 0)
    await sendFile(client, file, digest, signal, (done) => say("sending", done), onAttempt, projectId)
    return digest
  }, signal))
  const ended = moved.then(() => {}, () => {})
  outbox?.add({ until: () => ended, send: () => ended })
  return moved
}

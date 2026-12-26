import { useEffect, useRef, useState } from "react"
import { ApiError, type Client } from "../../api/client"
import { useConnection } from "../../app/Connection"
import { useSignal } from "../../ui/signal"
import { useCanvasStore } from "../context"
import { type Division, lasts } from "./shots"
import type { GenerationSpan } from "./videoPlan"

/** What's typed settles this long before a shot is read. */
const SETTLE_MS = 1200

/** The tools whose shots a Calcifer doesn't divide: it isn't asked again. */
const undivided = new WeakMap<Client, Set<string>>()

/** Has Qwen4 read the first of `shots` it hasn't, once its words settle, and hands on what it answers. A shot
 *  whose length is `unsaid` gets the one Qwen4 chooses. Answers which shot is being read, or was left as no machine is free, and
 *  what Qwen4 warned of in a shot as it is now. */
export function useDivision(name: string, tool: string, shots: GenerationSpan[], unsaid: (shot: GenerationSpan) => boolean, heard: (shot: GenerationSpan, answer: Division) => void) {
  const { client } = useConnection()
  const store = useCanvasStore()
  const machines = useSignal(store.machineSet)
  const [state, setState] = useState<{ id: string; is: "reading" | "later" }>()
  // What it answered, by the shot asked about: words typed back to what they were have their parts again at once.
  const answered = useRef(new Map<string, { shot: GenerationSpan; answer: Division }>())
  const keyOf = (shot: GenerationSpan) => JSON.stringify([shot.id, shot.prompt, lasts(shot)])
  const next = shots.find((shot) => answered.current.get(keyOf(shot))?.answer.segments?.length !== 0)
  const key = next && keyOf(next)
  const latest = useRef({ next, unsaid, heard })
  latest.current = { next, unsaid, heard }
  // biome-ignore lint/correctness/useExhaustiveDependencies: asked again when the shot's words or length change, or the machines do
  useEffect(() => {
    setState(undefined)
    if (!key || undivided.get(client)?.has(tool)) return
    const before = answered.current.get(key)
    if (before) return latest.current.heard(before.shot, before.answer)
    const stop = new AbortController()
    const settled = setTimeout(async () => {
      const shot = latest.current.next!
      setState({ id: shot.id, is: "reading" })
      try {
        if (!store.projectId || !(await store.ready(name)) || stop.signal.aborted) return
        const answer = await client.divideShot(store.projectId, store.servedName(name), shot.id, latest.current.unsaid(shot), stop.signal)
        if (stop.signal.aborted) return
        const held = { shot, answer: { ...answer, segments: answer.segments ?? [] } }
        // The shot it was asked about, and the shot as long as Qwen4 chose.
        for (const known of [key, keyOf({ ...shot, end: answer.end ?? shot.end })]) answered.current.set(known, held)
        setState(undefined)
        latest.current.heard(shot, answer)
      } catch (error) {
        if (stop.signal.aborted) return
        const no = error instanceof ApiError && (error.status === 404 || error.status === 405)
        if (no) undivided.set(client, (undivided.get(client) ?? new Set()).add(tool))
        setState(no ? undefined : { id: shot.id, is: "later" })
      }
    }, SETTLE_MS)
    return () => {
      clearTimeout(settled)
      stop.abort()
    }
  }, [client, store, name, tool, key, machines])
  return { state, warned: (shot: GenerationSpan) => answered.current.get(keyOf(shot))?.answer.warnings ?? [] }
}

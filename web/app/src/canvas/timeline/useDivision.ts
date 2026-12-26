import { useEffect, useRef, useState } from "react"
import { ApiError, type Client } from "../../api/client"
import { useConnection } from "../../app/Connection"
import { useSignal } from "../../ui/signal"
import { useCanvasStore } from "../context"
import { type Division, lasts } from "./shots"
import type { GenerationSpan } from "./videoPlan"

/** What's typed settles this long before a shot is read. */
const SETTLE_MS = 1200

/** Whether a Calcifer can make more than one shot in one go, once one was asked. */
const makes = new WeakMap<Client, boolean>()

/** Has Qwen4 read the first of `shots` it hasn't, once its words settle, and hands on what it answers. `able`: whether this Calcifer can make
 *  such a video at all, once known. A shot whose length is `unsaid` gets the one Qwen4 chooses. `state`: a shot being read, or left until a machine is free or it's rendered. */
export function useDivision(name: string, shots: GenerationSpan[], unsaid: (shot: GenerationSpan) => boolean, heard: (shot: GenerationSpan, answer: Division) => void) {
  const { client } = useConnection()
  const store = useCanvasStore()
  const machines = useSignal(store.machineSet)
  const [able, setAble] = useState(() => makes.get(client))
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
    if (!key || able === false) return
    const known = answered.current.get(key)
    if (known) return latest.current.heard(known.shot, known.answer)
    const stop = new AbortController()
    const settled = setTimeout(async () => {
      const shot = latest.current.next!
      setState({ id: shot.id, is: "reading" })
      try {
        if (!store.projectId || !(await store.ready(name)) || stop.signal.aborted) return
        const answer = await client.divideShot(store.projectId, store.servedName(name), shot.id, latest.current.unsaid(shot), stop.signal)
        if (stop.signal.aborted) return
        answered.current.set(key, { shot, answer: { ...answer, segments: answer.segments ?? [] } })
        makes.set(client, true)
        setAble(true)
        setState(undefined)
        latest.current.heard(shot, answer)
      } catch (error) {
        if (stop.signal.aborted) return
        const can = !(error instanceof ApiError && (error.status === 404 || error.status === 405))
        makes.set(client, can)
        setAble(can)
        setState(can ? { id: shot.id, is: "later" } : undefined)
      }
    }, SETTLE_MS)
    return () => {
      clearTimeout(settled)
      stop.abort()
    }
  }, [client, store, name, key, able === false, machines])
  return { able, state }
}

import { type ReactNode, useEffect, useRef, useState } from "react"
import type { Client } from "../api/client"
import { tookBack } from "../api/moving"
import type { Outbox } from "../api/outbox"
import { moveBytes } from "../api/upload"
import { useConnection } from "../app/Connection"
import { useReloadHold } from "../app/reload"
import { bytes, percentOf } from "./format"

/** A file on its way to Calcifer, or there: `digest` is what a request names it by, and is never shown. */
export interface Dropped {
  id: number
  name: string
  size?: number
  moving?: { stage: string; done: number }
  attempt?: number
  digest?: string
  failed?: string
}

let nextId = 0

/** Sends `file`, telling what changes of its row: null once a person stopped it, here or in the queue. Its digest, if it's sent. */
export async function send(client: Client, file: File, signal: AbortSignal, change: (change: Partial<Dropped> | null) => void, projectId?: string, outbox?: Outbox): Promise<string | undefined> {
  try {
    const digest = await moveBytes(client, file, signal, (moving) => change({ moving }), (attempt) => change({ attempt: attempt || undefined }), projectId, outbox)
    change({ digest, moving: undefined, attempt: undefined })
    return digest
  } catch (error) {
    change(tookBack(error) ? null : { failed: error instanceof Error ? error.message : String(error), moving: undefined })
  }
}

/** Files by what's dropped or chosen, sent by the one upload path as they arrive, whole or resuming. */
export function useFiles(start: Dropped[] = [], projectId?: string) {
  const { client, outbox } = useConnection()
  const [files, setFiles] = useState<Dropped[]>(start)
  const stops = useRef(new Map<number, AbortController>())
  const moving = files.some((file) => !file.digest && !file.failed)
  useReloadHold(moving)

  useEffect(() => {
    const held = stops.current
    return () => {
      for (const stop of held.values()) stop.abort()
    }
  }, [])

  const patch = (id: number, change: Partial<Dropped> | null) =>
    setFiles((now) => (change ? now.map((file) => (file.id === id ? { ...file, ...change } : file)) : now.filter((file) => file.id !== id)))

  const add = (chosen: File[], onSent?: (file: Dropped) => void) => {
    const added = chosen.map((file) => ({ file, row: { id: ++nextId, name: file.name, size: file.size } as Dropped }))
    setFiles((now) => [...now, ...added.map(({ row }) => row)])
    for (const { file, row } of added) {
      const stop = new AbortController()
      stops.current.set(row.id, stop)
      void send(client, file, stop.signal, (change) => patch(row.id, change), projectId, outbox)
        .then((digest) => {
          if (digest) onSent?.({ ...row, digest })
        })
        .finally(() => stops.current.delete(row.id))
    }
    return added.map(({ row }) => row.id)
  }

  const remove = (id: number) => {
    stops.current.get(id)?.abort()
    setFiles((now) => now.filter((file) => file.id !== id))
  }

  return { files, add, remove, moving }
}

/** Somewhere to drop files, or click for a selector. */
export function DropZone({ accept, multiple, onFiles, children }: { accept?: string; multiple?: boolean; onFiles: (files: File[]) => void; children: ReactNode }) {
  const picker = useRef<HTMLInputElement>(null)
  const [over, setOver] = useState(false)
  return (
    <div
      className={`dropzone ${over ? "over" : ""}`}
      onDragOver={(event) => {
        event.preventDefault()
        setOver(true)
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(event) => {
        event.preventDefault()
        event.stopPropagation()
        setOver(false)
        const dropped = [...event.dataTransfer.files]
        if (dropped.length) onFiles(multiple ? dropped : dropped.slice(0, 1))
      }}
    >
      <button type="button" className="more" onClick={() => picker.current?.click()}>
        {children}
      </button>
      <input
        ref={picker}
        className="picker"
        type="file"
        accept={accept}
        multiple={multiple}
        onChange={(event) => {
          const chosen = [...(event.target.files ?? [])]
          event.target.value = ""
          if (chosen.length) onFiles(chosen)
        }}
      />
    </div>
  )
}

export function FileRow({ file, label, onRemove, children }: { file: Dropped; label?: string; onRemove: () => void; children?: ReactNode }) {
  const state = file.failed
    ? file.failed
    : file.moving
      ? `${file.moving.stage === "reading" ? "Reading" : "Uploading"}, ${percentOf(file.moving.done)}%${file.attempt ? `, attempt ${file.attempt}/5` : ""}`
      : file.digest
        ? ""
        : "Waiting to upload"
  return (
    <div className={`filerow ${file.failed ? "bad" : ""}`}>
      {label && <code>{label}</code>}
      <span className="nm">{file.name}</span>
      {file.size !== undefined && <small>{bytes(file.size)}</small>}
      <small>{state}</small>
      {children}
      <span className="sp" />
      <button type="button" className="iconb" aria-label={`Remove ${file.name}`} onClick={onRemove}>
        ×
      </button>
    </div>
  )
}

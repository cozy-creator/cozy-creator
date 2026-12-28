import { AnimatePresence, m } from "framer-motion"
import { useCallback, useEffect, useRef, useState } from "react"
import type { DeletedItem } from "../api/calcifer"
import { useConnection } from "../app/Connection"
import { useAskedImage } from "../app/media"
import { leftWords, span } from "../panels/format"
import { Icon } from "../ui/Icon"
import { POPOVER_TRANSITION } from "../ui/motion"
import { say } from "../ui/notes"
import { useSignal } from "../ui/signal"
import { useCanvasStore } from "./context"
import "./RecentlyDeleted.css"

/** `just now`, `5m ago`, `2h 5m ago`. */
const since = (ms: number) => (ms < 60_000 ? "just now" : `${span(Math.floor(ms / 60_000) * 60)} ago`)

const called = (item: DeletedItem) => (item.take === undefined || item.take === null ? item.name : `${item.name}, ${item.noun ?? "take"} ${item.take}`)

function Picture({ project, item }: { project: string; item: DeletedItem }) {
  const { client } = useConnection()
  const image = useAskedImage(project, item.file ?? "", item.file ? client.thumb(project, item.file) : undefined)
  if (image.src) return <img key={image.request} src={image.src} alt="" draggable={false} onLoad={image.onLoad} onError={image.onError} />
  return <span className="gone-words">{item.words}</span>
}

/** What was deleted and can still come back, beside Undo, which reaches only what nothing was done after (cl-1860). */
export function RecentlyDeleted() {
  const store = useCanvasStore()
  const { client } = useConnection()
  const project = store.projectId
  const [open, setOpen] = useState(false)
  const [items, setItems] = useState<DeletedItem[]>()
  const [failed, setFailed] = useState(false)
  const [busy, setBusy] = useState<string>()
  const held = useRef<HTMLDivElement>(null)
  const button = useRef<HTMLButtonElement>(null)
  // Every edit moves the history, whoever made it, so an open list is read again after it.
  const entries = useSignal(store.history.entries)

  const read = useCallback(async () => {
    if (!project) return
    try {
      setItems((await client.deleted(project)).items)
      setFailed(false)
    } catch {
      setFailed(true)
    }
  }, [client, project])

  // biome-ignore lint/correctness/useExhaustiveDependencies: an edit since is why it reads again
  useEffect(() => {
    if (open) void read()
  }, [open, read, entries])

  useEffect(() => {
    if (!open) return
    const away = (event: PointerEvent) => {
      if (!held.current?.contains(event.target as Node)) setOpen(false)
    }
    window.addEventListener("pointerdown", away)
    return () => window.removeEventListener("pointerdown", away)
  }, [open])

  const act = async (id: string, what: string, go: () => Promise<unknown>) => {
    setBusy(id)
    try {
      await go()
    } catch (error) {
      say(what, error, { project: project ?? undefined })
    }
    setBusy(undefined)
    await read()
  }
  const restore = (item: DeletedItem) =>
    act(item.id, `Couldn't bring back ${called(item)}`, async () => {
      const back = await client.restoreDeleted(project!, item.id, { edit: crypto.randomUUID(), action: crypto.randomUUID() })
      if (back.was) say(`${back.was} is back as ${back.name}, as there's another ${back.was} now.`, undefined, { project: project ?? undefined })
    })

  if (!project) return null
  return (
    <div
      className="gone"
      ref={held}
      onKeyDown={(event) => {
        if (event.key === "Enter" || event.key === " ") return event.stopPropagation()
        if (!open || event.key !== "Escape") return
        event.stopPropagation()
        setOpen(false)
        button.current?.focus()
      }}
    >
      <button ref={button} type="button" className={`tb${open ? " on" : ""}`} aria-label="Recently deleted" title="Recently deleted" aria-haspopup="dialog" aria-expanded={open} onClick={() => setOpen(!open)}>
        <Icon name="trash" />
      </button>
      <AnimatePresence>
        {open && (
          <m.div key="gone" className="gone-list" role="dialog" aria-label="Recently deleted" initial={{ opacity: 0, y: -4 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -4 }} transition={POPOVER_TRANSITION}>
            <header>
              <b>Recently deleted</b>
              {!!items?.length && (
                <button type="button" disabled={busy !== undefined} onClick={() => act("all", "Couldn't delete them for good", () => client.forgetDeleted(project))}>
                  Delete all now
                </button>
              )}
            </header>
            {failed && <p>Couldn't read what was deleted.</p>}
            {!failed && items && !items.length && <p>Nothing. What you delete waits here before it's gone for good.</p>}
            {items?.map((item) => (
              <div className="gone-item" key={item.id}>
                <div className="gone-picture">
                  <Picture project={project} item={item} />
                </div>
                <div className="gone-what">
                  <b title={called(item)}>{called(item)}</b>
                  <span>
                    {[item.take === undefined || item.take === null ? item.takes > 1 && `${item.takes} takes` : false, since(Date.now() - item.at_ms), item.gone_ms ? leftWords((item.gone_ms - Date.now()) / 1000) : false].filter(Boolean).join(" · ")}
                  </span>
                </div>
                <button type="button" className="gone-back" disabled={busy !== undefined} aria-label={`Bring back ${called(item)}`} onClick={() => restore(item)}>
                  Bring back
                </button>
                <button type="button" className="gone-now" disabled={busy !== undefined} aria-label={`Delete ${called(item)} now`} title="Delete now, for good" onClick={() => act(item.id, `Couldn't delete ${called(item)} for good`, () => client.forgetDeleted(project, item.id))}>
                  <Icon name="close" />
                </button>
              </div>
            ))}
          </m.div>
        )}
      </AnimatePresence>
    </div>
  )
}

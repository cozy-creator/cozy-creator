import { AnimatePresence, m } from "framer-motion"
import { useCallback, useEffect, useRef, useState } from "react"
import type { DeletedItem } from "../api/calcifer"
import { useConnection } from "../app/Connection"
import { useAskedImage } from "../app/media"
import { leftWords, span } from "../panels/format"
import { Icon } from "../ui/Icon"
import { POPOVER_TRANSITION } from "../ui/motion"
import { here } from "../ui/inPlace"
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
  const [synced, setSynced] = useState(false)
  const [failed, setFailed] = useState(false)
  const [busy, setBusy] = useState(false)
  /** What's asked about before it goes for good. */
  const [asked, setAsked] = useState<DeletedItem[]>()
  const held = useRef<HTMLDivElement>(null)
  const button = useRef<HTMLButtonElement>(null)
  // Every edit moves the history, whoever made it, so an open list is read again after it.
  const entries = useSignal(store.history.entries)

  const read = useCallback(async () => {
    if (!project) return
    try {
      const deleted = await client.deleted(project)
      setItems(deleted.items)
      setSynced(Boolean(deleted.synced))
      setFailed(false)
    } catch {
      setFailed(true)
    }
  }, [client, project])

  // biome-ignore lint/correctness/useExhaustiveDependencies: an edit since is why it reads again
  useEffect(() => {
    setAsked(undefined)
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

  // What was pressed goes from the list with its row or its question: the keys stay here, so Escape still closes it.
  useEffect(() => {
    if (open && document.activeElement === document.body) button.current?.focus()
  })

  const act = async (what: string, go: () => Promise<unknown>) => {
    setBusy(true)
    try {
      await go()
    } catch (error) {
      here(what, error, { project: project ?? undefined })
    }
  }
  const settle = async () => {
    setAsked(undefined)
    await read()
    setBusy(false)
  }
  const restore = async (item: DeletedItem) => {
    await act(`Couldn't bring back ${called(item)}`, async () => {
      const back = await client.restoreDeleted(project!, item.id, { edit: crypto.randomUUID(), action: crypto.randomUUID() })
      if (back.was) here(`${back.was} is back as ${back.name}, as there's another ${back.was} now.`, undefined, { project: project ?? undefined })
    })
    await settle()
  }
  /** Each by its own id, so only what was listed goes. */
  const forget = async (items: DeletedItem[]) => {
    for (const item of items) await act(`Couldn't delete ${called(item)} for good`, () => client.forgetDeleted(project!, item.id))
    await settle()
  }

  if (!project) return null
  return (
    <div
      className="gone"
      ref={held}
      onKeyDown={(event) => {
        if (event.key === "Enter" || event.key === " ") return event.stopPropagation()
        if (!open || event.key !== "Escape") return
        event.stopPropagation()
        if (asked) return setAsked(undefined)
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
                <button type="button" disabled={busy} onClick={() => setAsked(items)}>
                  Delete all now
                </button>
              )}
            </header>
            {asked && (
              <div className="gone-ask" role="alertdialog" aria-label="Delete for good">
                <p>Delete {asked.length === 1 ? called(asked[0]) : `all ${asked.length}`} for good? {asked.length === 1 ? "It" : "They"} can't be brought back after that.{synced && " Computers this project was synced with keep their copy."}</p>
                <button type="button" autoFocus disabled={busy} onClick={() => setAsked(undefined)}>
                  Keep
                </button>
                <button type="button" className="gone-now" disabled={busy} onClick={() => forget(asked)}>
                  Delete for good
                </button>
              </div>
            )}
            {failed && <p>Couldn't read what was deleted.</p>}
            {!failed && items && !items.length && <p>Nothing. A box you delete stays here for 3 hours, a take until you delete it here.</p>}
            {items?.map((item) => (
              <div className="gone-item" key={item.id}>
                <div className="gone-picture">
                  <Picture project={project} item={item} />
                </div>
                <div className="gone-what">
                  <b title={called(item)}>{called(item)}</b>
                  <span>
                    {[item.take === undefined || item.take === null ? item.takes > 1 && `${item.takes} takes` : false, since(Date.now() - item.at_ms), item.gone_ms ? leftWords((item.gone_ms - Date.now()) / 1000) : "stays until you delete it here"].filter(Boolean).join(" · ")}
                  </span>
                </div>
                <button type="button" className="gone-back" disabled={busy} aria-label={`Bring back ${called(item)}`} onClick={() => restore(item)}>
                  Bring back
                </button>
                <button type="button" className="gone-now" disabled={busy} aria-label={`Delete ${called(item)} now`} onClick={() => setAsked([item])}>
                  Delete now
                </button>
              </div>
            ))}
          </m.div>
        )}
      </AnimatePresence>
    </div>
  )
}

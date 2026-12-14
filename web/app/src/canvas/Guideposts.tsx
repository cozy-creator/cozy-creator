import { useEffect, useRef, useState, type PointerEvent } from "react"
import type { Guidepost } from "../api/calcifer"
import { Icon } from "../ui/Icon"
import { useSignal } from "../ui/signal"
import { useBoard, useNodesValue } from "./board/context"
import { useCanvasStore } from "./context"
import { postBox, type Guideposts as Posts } from "./guidepostLayout"
import type { Box } from "./graph"
import "./Guideposts.css"

/** The board supplies world coordinates, so moving an owner never writes a second position. */
export function Guideposts() {
  const store = useCanvasStore()
  const posts = useSignal(store.guideposts)
  return Object.keys(posts).length ? <OnBoard posts={posts} /> : null
}

function OnBoard({ posts }: { posts: Posts }) {
  const store = useCanvasStore()
  const editing = useSignal(store.editingGuidepost)
  const nodes = useNodesValue(nodes => nodes)
  const byName = new Map(nodes.map(node => [node.data.name, node]))
  return Object.keys(posts).map(id => {
    const host = posts[id].host
    const node = host && byName.get(store.resolveName(host))
    const box = postBox(posts, id, node ? node.bounds : undefined)
    return <Post key={id} id={id} posts={posts} box={box} begin={id === editing} />
  })
}

function Post({ id, posts, box, begin }: { id: string; posts: Posts; box: Box; begin: boolean }) {
  const post = posts[id]
  const store = useCanvasStore(), board = useBoard()
  const [original, setEditing] = useState<Guidepost | null>(() => store.guidepostDrafts.get(id)?.original ?? null)
  const editing = post.expanded ? original : null
  const [draft, setDraft] = useState(() => store.guidepostDrafts.get(id)?.text ?? "")
  const [busy, setBusy] = useState(false)
  const [failed, setFailed] = useState(false)
  const [offset, setOffset] = useState<{ x: number; y: number } | null>(null)
  const drag = useRef<{ x: number; y: number; zoom: number; pointer: number } | null>(null)
  const input = useRef<HTMLTextAreaElement>(null)
  const editButton = useRef<HTMLButtonElement>(null)
  const writing = useRef(false)
  const start = () => {
    if (busy || editing) return
    setEditing(post)
    setDraft(post.text)
    setFailed(false)
  }
  useEffect(() => {
    if (begin) { store.editingGuidepost.set(null); start() }
  }, [begin, store])
  useEffect(() => {
    if (editing) input.current?.focus({ preventScroll: true })
  }, [editing])
  const change = async (next: Guidepost | null, original = post) => {
    if (writing.current) return false
    writing.current = true
    setBusy(true)
    const ok = await store.changeGuidepost(id, original, next)
    writing.current = false
    setBusy(false)
    return ok
  }
  const close = (restore = true) => {
    store.guidepostDrafts.delete(id)
    setEditing(null)
    setFailed(false)
    if (restore) requestAnimationFrame(() => editButton.current?.focus({ preventScroll: true }))
  }
  const save = async (restore = true) => {
    if (!editing || writing.current) return
    if (draft === editing.text) { close(restore); return }
    // Keep an unsaved draft if another window changed this note. Never replace the other writer on blur.
    if (editing.text !== post.text || !(await change({ ...post, text: draft }))) {
      setFailed(true)
      return
    }
    close(restore)
  }
  const down = (event: PointerEvent<HTMLButtonElement>) => {
    if (editing || busy || event.button !== 0 || !event.isPrimary) return
    drag.current = { x: event.clientX, y: event.clientY, zoom: board.getViewport().zoom, pointer: event.pointerId }
    event.currentTarget.setPointerCapture(event.pointerId)
  }
  const move = (event: PointerEvent<HTMLButtonElement>) => {
    const from = drag.current
    if (!from || from.pointer !== event.pointerId) return
    const dx = event.clientX - from.x, dy = event.clientY - from.y
    if (!offset && Math.hypot(dx, dy) < 5) return
    setOffset({ x: dx / from.zoom, y: dy / from.zoom })
    const name = store.canvasAt(event.clientX, event.clientY)
    store.setHot(name && store.get(name)?.asset ? name : null)
  }
  const cancel = () => {
    drag.current = null
    setOffset(null)
    store.setHot(null)
  }
  const drop = (event: PointerEvent<HTMLButtonElement>) => {
    const from = drag.current
    if (!from || from.pointer !== event.pointerId) return
    const name = store.canvasAt(event.clientX, event.clientY)
    const delta = { x: event.clientX - from.x, y: event.clientY - from.y }
    cancel()
    if (Math.hypot(delta.x, delta.y) < 5) return
    const next = { ...post, x: Math.round(box.x + delta.x / from.zoom), y: Math.round(box.y + delta.y / from.zoom) }
    if (name && store.get(name)?.asset) next.host = name
    else delete next.host
    void change(next)
  }
  const detach = () => {
    const next = { ...post, x: box.x, y: box.y }
    delete next.host
    void change(next)
  }
  const expanded = post.expanded
  return <section className="guidepost canvas-control" data-guidepost={id} data-host={post.host || undefined}
    data-expanded={expanded} data-dragging={offset ? "" : undefined}
    aria-label={post.host ? `Guidepost on ${post.host}` : "Guidepost"} aria-busy={busy}
    style={{ left: box.x + (offset?.x ?? 0), top: box.y + (offset?.y ?? 0), width: box.w, height: box.h }}
    onClick={e => e.stopPropagation()} onDoubleClick={e => e.stopPropagation()} onPointerDown={e => e.stopPropagation()}
    onContextMenu={e => e.stopPropagation()} onKeyDown={e => e.stopPropagation()}>
    <header>
      <button type="button" className="guidepost-grip" disabled={busy || !!editing}
        title="Drag to move. Drop onto a node to attach." aria-label="Move guidepost"
        onPointerDown={down} onPointerMove={move} onPointerUp={drop} onPointerCancel={cancel}
        onLostPointerCapture={() => { if (drag.current) cancel() }}
        onKeyDown={e => {
          if (e.key === "Escape") { cancel(); return }
          if (!e.key.startsWith("Arrow") || post.host) return
          e.preventDefault()
          const step = e.shiftKey ? 40 : 12
          void change({ ...post, x: post.x + (e.key === "ArrowLeft" ? -step : e.key === "ArrowRight" ? step : 0),
            y: post.y + (e.key === "ArrowUp" ? -step : e.key === "ArrowDown" ? step : 0) })
        }}>
        <span className="grip-dots" aria-hidden="true" />
        <span>{expanded ? post.host || "Guidepost" : post.text.trim().split("\n")[0] || "Guidepost"}</span>
      </button>
      {editing ? <>
        <button type="button" aria-label="Cancel edit" disabled={busy} onClick={() => close()}><Icon name="close" /></button>
        <button type="button" aria-label="Save guidepost" disabled={busy} onClick={() => void save()}><Icon name="check" /></button>
      </> : <>
        {expanded && post.host && <button type="button" disabled={busy} title="Detach from node" aria-label="Detach guidepost" onClick={detach}><Icon name="unlink" /></button>}
        {expanded && <button type="button" disabled={busy} title="Remove guidepost" aria-label="Remove guidepost" onClick={() => void change(null)}><Icon name="trash" /></button>}
        <button type="button" aria-label={expanded ? "Collapse guidepost" : "Expand guidepost"} aria-expanded={expanded} disabled={busy}
          onClick={() => void change({ ...post, expanded: !expanded })}><Icon name={expanded ? "minus" : "plus"} /></button>
      </>}
    </header>
    {expanded && (editing ? <>
      <textarea ref={input} aria-label="Guidepost text" placeholder="What should someone know here?" value={draft} readOnly={busy}
        onChange={event => {
          store.guidepostDrafts.set(id, { original: editing, text: event.target.value })
          setDraft(event.target.value)
        }}
        onBlur={e => { if (!failed && !e.currentTarget.closest(".guidepost")?.contains(e.relatedTarget as Node | null)) void save(false) }}
        onKeyDown={event => {
          if (event.nativeEvent.isComposing) return
          if (event.key === "Escape") { event.preventDefault(); close() }
          if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) { event.preventDefault(); void save() }
        }} />
      {failed && <div className="guidepost-conflict" role="alert">Draft kept. {editing.text !== post.text ?
        <button type="button" onClick={() => { setEditing(post); setFailed(false) }}>Review my draft again</button> : "Try saving again."}</div>}
    </> : <button ref={editButton} type="button" className="guidepost-text" aria-label="Edit guidepost" onClick={start}>
      {post.text.trim() ? post.text : <em>Click to write…</em>}
    </button>)}
  </section>
}

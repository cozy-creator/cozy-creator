import { useRef, useState } from "react"
import { Icon } from "../../ui/Icon"
import { useSignal } from "../../ui/signal"
import { candidates, type Candidate } from "../compare"
import { useCanvasStore } from "../context"
import { Thumb } from "../media/Thumb"
import { FPS } from "../ranges"
import type { NodeRecord } from "../state"
import { STILL_S, timecode } from "../timeline/model"
import { Animatic } from "./Animatic"
import { animatic, readBoard, resolvePanel, type Shot } from "./model"
import "./storyboard.css"

function Duration({ shot, update }: { shot: Shot; update: (frames: number) => void }) {
  const [editing, setEditing] = useState<string>()
  const frames = Math.round(Number(editing) * FPS)
  const valid = Number.isSafeInteger(frames) && frames >= Math.max(1, shot.panels.length)
  return (
    <label className="sb-duration">
      <input
        aria-label="Duration in seconds"
        type="number"
        min={Math.max(1, shot.panels.length) / FPS}
        step="any"
        value={editing ?? Number((shot.frames / FPS).toFixed(3))}
        aria-invalid={editing !== undefined && !valid}
        onChange={event => setEditing(event.target.value)}
        onKeyDown={event => { if (event.key === "Enter") event.currentTarget.blur() }}
        onBlur={() => {
          if (valid && frames !== shot.frames) update(frames)
          setEditing(undefined)
        }}
      />
      s
    </label>
  )
}

function Panels({ shot, sources, change }: {
  shot: Shot
  sources: ReadonlyMap<string, Candidate>
  change: (shot: Shot) => void
}) {
  const [picking, setPicking] = useState<string | null>(null)
  const inserting = picking === ""
  return (
    <>
      <div className="sb-pictures">
        {!shot.panels.length && <span>Text only</span>}
        {shot.panels.map((panel, index) => {
          const item = resolvePanel(panel, sources)
          return (
            <figure key={panel.id}>
              {item ? <Thumb sha256={item.sha256} cardWidth={320} /> : <span>Missing take</span>}
              <figcaption title={item?.label}>
                {item && <Icon name={item.file.field === "video" ? "video" : "picture"} />}
                <button type="button" className="sb-source" aria-label={`${item ? "Replace" : "Relink"} panel ${index + 1}`}
                  onClick={() => setPicking(panel.id)} disabled={!sources.size}>{item?.label ?? "Relink"}</button>
                <button type="button" className="tb" aria-label="Remove panel" onClick={() => change({
                  ...shot, panels: shot.panels.filter(other => other.id !== panel.id),
                })}><Icon name="trash" /></button>
              </figcaption>
            </figure>
          )
        })}
      </div>
      {picking !== null && sources.size > 0 ? (
        <select
          autoFocus
          aria-label="Choose a take"
          value=""
          onBlur={() => setPicking(null)}
          onChange={event => {
            const source = sources.get(event.target.value)
            if (!source) return
            const pin = { takeId: source.id, sha256: source.sha256 }
            const panels = inserting
              ? [...shot.panels, { id: crypto.randomUUID(), ...pin }]
              : shot.panels.map(panel => panel.id === picking ? { ...panel, ...pin } : panel)
            change({ ...shot, panels })
            setPicking(null)
          }}
        >
          <option disabled value="">{inserting ? "Choose an image or video take" : "Choose a replacement take"}</option>
          {[...sources.values()].map(item => (
            <option key={item.id} value={item.id}>{item.label} · {item.file.field}{item.approved ? " ✓" : ""}</option>
          ))}
        </select>
      ) : sources.size ? (
        <button type="button" className="tb" onClick={() => setPicking("")} disabled={shot.frames <= shot.panels.length}>
          <Icon name="plus" /> Add panel
        </button>
      ) : <small>Import an image or video on Canvas to add a panel.</small>}
    </>
  )
}

export function Storyboard({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  const added = useRef<string | null>(null)
  const [plan, setPlan] = useState<ReturnType<typeof animatic>>()
  // Other nodes can finish a take, be removed, or be renamed while this board is open.
  useSignal(store.sceneRevision)
  const board = readBoard(view)
  if (!board) return <p role="alert">This storyboard cannot be read. Its shots have been left untouched.</p>
  const { shots } = board
  const sources = new Map(candidates(store.takenBesides(name).flatMap(other => {
    const asset = store.get(other)?.asset
    return asset && !asset.fields?.storyboard && !asset.fields?.character ? [asset] : []
  })).map(item => [item.id, item]))
  const frames = shots.reduce((total, shot) => total + shot.frames, 0)
  const save = (next: Shot[]) => void store.setField(name, "storyboard", { ...board, shots: next })
  const change = (shot: Shot, typing = false) => {
    const next = shots.map(item => item.id === shot.id ? shot : item)
    if (typing) store.setDraft(name, "storyboard", { ...board, shots: next })
    else save(next)
  }
  const move = (from: number, to: number) => {
    const next = [...shots]
    next.splice(to, 0, next.splice(from, 1)[0])
    save(next)
  }
  const add = () => {
    const id = crypto.randomUUID()
    added.current = id
    save([...shots, { id, scene: shots.at(-1)?.scene ?? "", notes: "", frames: FPS * STILL_S, panels: [] }])
  }
  return (
    <section className="storyboard canvas-control" data-asset={name} data-kind="storyboard" aria-label="Storyboard">
      {plan ? <Animatic plan={plan} close={() => setPlan(undefined)} /> : <>
        <div className="sb-bar">
          <strong>{shots.length} {shots.length === 1 ? "shot" : "shots"}</strong>
          <span>{timecode(frames, FPS)} · {FPS} fps</span>
          <button type="button" className="tb" disabled={!shots.length} onClick={() => setPlan(animatic(shots, sources))}>
            <Icon name="play" /> Play
          </button>
          <button type="button" className="tb" onClick={add}><Icon name="plus" /> Add shot</button>
        </div>
        {!shots.length && <p className="sb-empty">Add a shot to start. You can plan the timing before you have pictures.</p>}
        <div className="sb-grid">
          {shots.map((shot, i) => (
            <article key={shot.id} className="sb-shot" aria-label={`Shot ${i + 1}`}>
              <div className="sb-heading">
                <strong>Shot {i + 1}</strong>
                <Duration shot={shot} update={frames => change({ ...shot, frames })} />
                <button className="tb" type="button" aria-label="Move shot earlier" disabled={!i} onClick={() => move(i, i - 1)}><Icon name="back" /></button>
                <button className="tb" type="button" aria-label="Move shot later" disabled={i + 1 === shots.length} onClick={() => move(i, i + 1)}><Icon name="forward" /></button>
                <button className="tb" type="button" aria-label="Remove shot" onClick={() => save(shots.filter(item => item.id !== shot.id))}><Icon name="trash" /></button>
              </div>
              <input aria-label="Scene" placeholder="Scene" value={shot.scene} onBlur={() => void store.save(name)}
                onChange={event => change({ ...shot, scene: event.target.value }, true)} />
              <Panels shot={shot} sources={sources} change={change} />
              <textarea ref={element => {
                if (element && added.current === shot.id) {
                  added.current = null
                  element.focus()
                }
              }} aria-label="Shot notes" placeholder="Action, framing or dialogue" rows={3} value={shot.notes} onBlur={() => void store.save(name)}
                onChange={event => change({ ...shot, notes: event.target.value }, true)} />
            </article>
          ))}
        </div>
      </>}
    </section>
  )
}

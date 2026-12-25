import { useRef, useState } from "react"
import { Icon } from "../../ui/Icon"
import { say } from "../../ui/notes"
import { useSignal } from "../../ui/signal"
import { isRenderAsked, isRenderCanceling, type NodeRecord } from "../CanvasStore"
import { Status } from "../card/FocusFooter"
import { useCanvasStore } from "../context"
import { FocusReferences } from "../FocusReferences"
import { Thumb } from "../Media"
import { BufferedImage } from "../BufferedImage"
import { FocusFrame } from "../FocusFrame"
import { useAssetVersions } from "../useAssetVersions"
import { nameKey } from "../names"
import type { FocusReferenceItem } from "../referenceColumn"
import { newTakeId, takingOf, valueIn } from "../shown"
import { editLook, importRaws, removeRaw, update } from "./edit"
import { rawPin } from "./references"
import { canName, characterOf, type Character, type Look } from "./model"
import "./CharacterFocus.css"

type Props = { name: string; view: NodeRecord }

export function CharacterFocus(props: Props) {
  const character = characterOf(valueIn(props.view, "character"))
  if (!character) return <p role="alert">This Character could not be read. Its references have been left unchanged.</p>
  return <Focus {...props} character={character} />
}

/** Source media belongs to the Character even if the original file node is deleted. */
function References({ name, view, character }: Props & { character: Character }) {
  const store = useCanvasStore()
  const pick = useRef<HTMLInputElement>(null)
  useSignal(store.names)
  const refs = character.raws.map((raw, i): FocusReferenceItem => {
    const pin = character.rawPins[i]
    const mention = raw.slice(1, -1)
    const target = store.mentionOf(mention, name)
    return {
      key: pin.sha256, mention, displayName: mention, targetName: target?.name ?? mention,
      sha256: pin.sha256, kind: "image", kindLabel: "Image", role: "reference",
      missing: false, making: false, clickable: Boolean(rawPin(store, name, raw, pin)),
    }
  })
  return (
    <FocusReferences refs={refs} remove={(mention) => removeRaw(store, view.id, `<${mention}>`)}>
      <button type="button" className="tb" onClick={() => pick.current?.click()}>
        <Icon name="plus" /> Add photos
      </button>
      <input hidden ref={pick} aria-label="Character files" type="file" multiple accept="image/*"
        onChange={(event) => {
          const files = Array.from(event.currentTarget.files ?? [])
          if (files.length) importRaws(store, view, files)
          event.currentTarget.value = ""
        }} />
    </FocusReferences>
  )
}

function Sheet({ label, sha, path, active, activate }: {
  label: string
  sha: string
  path?: string
  active: boolean
  activate(): void
}) {
  const [pixels, setPixels] = useState<{ width: number; height: number }>()
  return (
    <section className="character-sheet canvas-control" data-looked-at="" aria-label={label}
      onPointerDownCapture={activate} onFocusCapture={activate} onWheelCapture={activate}>
      <h3>{label}</h3>
      <FocusFrame aspect={pixels ? pixels.width / pixels.height : 1} pixels={pixels} active={active}>
        <BufferedImage sha256={sha} originalPath={path} neighbors={[]} onSize={(_, size) => setPixels(size)} />
      </FocusFrame>
    </section>
  )
}

function Focus({ name, view, character }: Props & { character: Character }) {
  const store = useCanvasStore()
  const [active, setActive] = useState("default")
  const [renaming, setRenaming] = useState<string>()
  const [viewed, setViewed] = useState<Record<string, string>>({})
  const [draft, setDraft] = useState(false)
  const look = character.looks.find((l) => l.id === active) ?? character.looks[0]
  const source = character.looks.find((l) => l.id === (look.sourceLookId ?? "default"))
  const hasSource = source?.takes.some((t) => t.id === (look.fromTakeId ?? source.approved))
  const selected = look.takes.find((t) => t.id === look.approved)
  const take = look.takes.find((t) => t.id === viewed[look.id]) ?? selected ?? look.takes.at(-1)
  const [sheet, setSheet] = useState<"face" | "body">("body")
  const { data } = useAssetVersions(name, view, take?.body, Boolean(take))
  // A Look can inherit its face from an earlier take. Match each file independently.
  const originals = [...Object.values(view.asset?.files ?? {}), ...(data?.versions.flatMap(v => Object.values(v.files)) ?? [])]
  const path = (sha: string) => originals.find(file => file.sha256 === sha && !file.absent)?.path
  const current = take && selected === take
  const caption = (current && look.description !== undefined ? look.description : take?.description) ?? ""
  const invalidCaption = /[<>\[\]]/.test(caption)
  const pending = takingOf(view)[0]
  const busy = Boolean(pending || isRenderAsked(view) || view.ui.queued || view.asset?.making?.length || view.asset?.standing === "making")
  const waiting = !!view.ui.waiting
  const isBase = look.id === "default"
  const save = () => void store.save(name)
  const change = (mutate: (current: Look) => Look, typing = false) =>
    update(store, view.id, editLook(look.id, mutate), typing)
  const preview = (id: string) => {
    setViewed((v) => ({ ...v, [look.id]: id }))
    setDraft(false)
  }
  const approve = (id: string) => {
    preview(id)
    void change((l) => l.approved !== id && l.takes.some((t) => t.id === id)
      ? { ...l, approved: id, description: undefined }
      : l)
  }

  function prepare() {
    if (busy || waiting) return
    // Calcifer attaches the result to the project even after this page is gone.
    // Only the preview of a newly requested take is local to the page.
    const id = newTakeId()
    preview(id)
    store.run(name, { characterLook: look.id, take: id })
  }

  function addLook() {
    if (!selected) return
    let index = 1
    while (!canName(character.looks, "Look" + index, "")) index++
    const next: Look = { id: crypto.randomUUID(), name: "Look" + index, prompt: "", takes: [], sourceLookId: look.id, fromTakeId: selected.id }
    void update(store, view.id, (c) => ({ ...c, looks: [...c.looks, next] }))
    setActive(next.id)
    setDraft(false)
    setRenaming(next.id)
  }

  function rename(value: string) {
    setRenaming(undefined)
    if (look.name === value) return
    if (!canName(character.looks, value, look.id)) {
      say("Choose an unused Look name with at least one letter. Use letters, digits, underscores or hyphens.")
      return
    }
    void change((l) => {
      const aliases = [...new Set([...(l.aliases ?? []), l.name])].filter((alias) => nameKey(alias) !== nameKey(value))
      return { ...l, name: value, aliases }
    })
  }

  const progress = busy ? (
    <div className="character-progress">
      <span role="status">{isRenderCanceling(view) ? "Canceling…" : view.run?.progress?.stage || "Preparing…"}</span>
      <button type="button" className="tb" disabled={isRenderCanceling(view)}
        onClick={() => pending ? store.cancelTake(name, pending) : store.cancelRender(name)}>Cancel</button>
    </div>
  ) : waiting || view.asset?.failure ? <Status name={name} view={view} /> : null

  return (
    <div className={`card here focus-card has-refs character-focus${look.takes.length < 2 ? " has-no-takes" : ""}`} data-asset={name} data-kind="character"
      onDragEnter={(e) => e.stopPropagation()}
      onDragOver={(e) => { e.preventDefault(); e.stopPropagation() }}
      onDrop={(e) => {
        e.preventDefault()
        e.stopPropagation()
        if (e.dataTransfer.files.length) importRaws(store, view, [...e.dataTransfer.files])
      }}>
      <References name={name} view={view} character={character} />

      <main className="character-main canvas-control">
        <div className="character-tabs" role="tablist" aria-label="Looks">
          {character.looks.map((item) => renaming === item.id && look === item ? (
            <input key={item.id} autoFocus aria-label="Look name" defaultValue={item.name}
              onFocus={(e) => e.target.select()} onBlur={(e) => rename(e.currentTarget.value)}
              onKeyDown={(e) => {
                e.stopPropagation()
                if (e.key === "Enter") e.currentTarget.blur()
                if (e.key === "Escape") { e.currentTarget.value = item.name; e.currentTarget.blur() }
              }} />
          ) : (
            <button type="button" key={item.id} className="tb" role="tab" aria-selected={look === item}
              onClick={() => { setActive(item.id); setDraft(false) }}
              onDoubleClick={() => { if (item.id !== "default") setRenaming(item.id) }}>
              {item.name}
            </button>
          ))}
          {!isBase && <button type="button" className="iconb" aria-label="Rename Look" title="Rename Look"
            onClick={() => setRenaming(look.id)}><Icon name="edit" /></button>}
          <button type="button" className="iconb" aria-label="Create Look" disabled={!selected}
            title={selected ? "Create Look" : "Prepare the Character first"} onClick={addLook}><Icon name="plus" /></button>
        </div>

        {take && !draft ? (
          <>
            <div className="character-sheets">
              <Sheet key={"body-" + take.body} label="Character sheet" sha={take.body} path={path(take.body)} active={sheet === "body"} activate={() => setSheet("body")} />
              <Sheet key={"face-" + take.face} label="Facial expression sheet" sha={take.face} path={path(take.face)} active={sheet === "face"} activate={() => setSheet("face")} />
            </div>
            <div className="character-caption">
              <label htmlFor="look-description">Description</label>
              {current ? (
                <button type="button" className="tb" aria-label="New Take" disabled={busy || waiting}
                  onClick={() => setDraft(true)}>New take</button>
              ) : (
                <button type="button" className="tb" onClick={() => approve(take.id)}>Use these sheets</button>
              )}
              {invalidCaption && <span role="alert">Use plain text without brackets.</span>}
              <textarea id="look-description" aria-invalid={invalidCaption} key={take.id} value={caption} rows={3}
                readOnly={!current} onBlur={save} onChange={(event) => {
                  const description = event.target.value
                  void change((l) => l.approved === take.id ? { ...l, description } : l, true)
                }} />
              {progress}
            </div>
          </>
        ) : (
          <div className="character-draft">
            <h2>{isBase ? "Prepare Character" : look.name}</h2>
            {isBase ? <p>Drop photos here to create both sheets. Use one clear foreground person per photo.</p> : (
              <textarea key={look.id} aria-label="Look instructions" rows={3}
                placeholder="Describe the new Look…" value={look.prompt} onBlur={save}
                onChange={(e) => {
                  const prompt = e.target.value
                  void change((l) => ({ ...l, prompt }), true)
                }} />
            )}
            {!isBase && !hasSource && <p>Select a take in {source?.name ?? "the starting Look"} first.</p>}
            {progress}
            {!busy && !waiting && (
              <button type="button" className="tb primary"
                disabled={isBase ? !character.rawPins.length : !hasSource || !look.prompt.trim()}
                onClick={prepare}>{isBase ? "Prepare Character" : "Generate"}</button>
            )}
            {take && <button className="tb" type="button" onClick={() => setDraft(false)}>Back to sheets</button>}
          </div>
        )}
      </main>

      {look.takes.length > 1 && (
        <div className="here-side image-history media-history canvas-control" aria-label="Takes">
          <div className="takes canvas-control">
            {look.takes.map((t, i) => (
              <span key={t.id} className="take-at media-version-entry">
                <span className="variant-number" aria-hidden="true">v{i + 1}</span>
                <button type="button" data-take={i + 1} aria-label={`Take ${i + 1}`}
                  aria-pressed={!draft && take?.id === t.id} aria-current={look.approved === t.id}
                  title={look.approved === t.id ? "In use" : "Preview this take"}
                  className={`take ${!draft && take?.id === t.id ? "on" : ""} ${look.approved === t.id ? "approved" : ""}`}
                  onClick={() => preview(t.id)}>
                  <span className="take-thumb"><Thumb sha256={t.body} cardWidth={192} /></span>
                </button>
              </span>
            )).reverse()}
          </div>
        </div>
      )}
    </div>
  )
}

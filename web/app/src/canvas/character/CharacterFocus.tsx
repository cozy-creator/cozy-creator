import { useLayoutEffect, useRef, useState } from "react"
import { useAskedImage } from "../../app/media"
import { useConnection } from "../../app/Connection"
import { Icon } from "../../ui/Icon"
import { say } from "../../ui/notes"
import { useSignal } from "../../ui/signal"
import type { NodeRecord } from "../CanvasStore"
import { useCanvasStore } from "../context"
import { FocusReferences } from "../FocusReferences"
import { Thumb } from "../Media"
import { projectMediaCandidates } from "../mediaPicker"
import { nameKey } from "../names"
import { collectFocusReferences } from "../referenceColumn"
import { hexOf, valueIn } from "../shown"
import { addRaw, appendTake, editLook, generate, importRaws, jobKey, pending, removeRaw, update } from "./edit"
import { rawPin } from "./references"
import { canName, characterOf, type Character, type Look } from "./model"
import "./CharacterFocus.css"

type Props = { name: string; view: NodeRecord }

// Match the binder's description grammar. Look instructions can include markup,
// but the reusable appearance text is plain prose.
const reservedText = /[<>\[\]]|(?:subject_definitions|summary|retention_analysis|detailed_description|integrated_multimodal_description|overall_soundscape|non_diegetic_music):/i
const descriptionHelp = "Remove brackets and model section headings from the description."

export function CharacterFocus(props: Props) {
  const character = characterOf(valueIn(props.view, "character"))
  if (!character) return <p role="alert">This character could not be read. Its references have been left unchanged.</p>
  return <Focus {...props} character={character} />
}

/** The list is shared across Looks. The selected take is pinned at import, even if the source later changes. */
function References({ name, view, character }: Props & { character: Character }) {
  const store = useCanvasStore()
  const pick = useRef<HTMLInputElement>(null)
  useSignal(store.names)
  const tools = useSignal(store.tools)
  const refs = collectFocusReferences(store, name, view, tools, { fields: { raws: character.raws } }).map((item) => {
    if (item.kind !== "image" && !item.missing) {
      return { ...item, unused: "Images only. Remove this reference.", roleLabel: "Images only", clickable: false, sha256: undefined }
    }
    const raw = `<${item.mention}>`
    const pin = character.rawPins?.[character.raws.indexOf(raw)]
    if (!pin || rawPin(store, name, raw, pin)) return item
    return { ...item, missing: true, clickable: false, sha256: undefined }
  })
  const sources = projectMediaCandidates({
    names: store.namesLike("", name),
    accept: "image",
    kindOf: (source) => store.kindOf(source, name),
    fileOf: (source) => store.fileOf(source, name),
  }).flatMap(({ mention }) => {
    const source = store.fileOf(mention, name)
    if (!source?.number || source.absent || source.field !== "image") return []
    const raw = `<${mention}.${source.number}>`
    return character.raws.includes(raw) ? [] : [raw]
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
      {!!sources.length && (
        <select aria-label="Add existing reference" value="" onChange={(e) => addRaw(store, view.id, e.target.value)}>
          <option value="" disabled>From project…</option>
          {sources.map((ref) => <option key={ref} value={ref}>{ref.slice(1, -1)}</option>)}
        </select>
      )}
    </FocusReferences>
  )
}

function Sheet({ label, sha, original, identity }: { label: string; sha: string; original?: string; identity?: string }) {
  const [showCrop, setShowCrop] = useState(false)
  if (identity && showCrop) {
    label = "Identity reference"
    sha = identity
    original = undefined
  }
  const store = useCanvasStore()
  const { client } = useConnection()
  const [zoomed, setZoomed] = useState(false)
  const button = useRef<HTMLButtonElement>(null)
  const project = store.projectId
  // Generated sheets use the native 2048px preview. For larger imported sheets
  // upgrade to the original on zoom, keeping the preview until it arrives.
  const path = zoomed && project && original ? client.file(project, original) : undefined
  const full = useAskedImage(project, sha, path, () => store.active && store.projectId === project)
  const [ready, setReady] = useState<string>()
  const center = () => {
    const el = button.current
    const viewport = el?.closest(".character-sheets")
    if (!el || !viewport) return
    viewport.scrollLeft = (el.clientWidth - viewport.clientWidth) / 2
    viewport.scrollTop = (el.clientHeight - viewport.clientHeight) / 2
  }
  useLayoutEffect(() => { if (zoomed) center() }, [zoomed, ready])
  return (
    <section className="character-sheet">
      <h3>{label}{identity && !zoomed && (
        <button type="button" className="tb" onClick={() => setShowCrop(!showCrop)}>
          {showCrop ? "Show expressions" : "Show identity reference"}
        </button>
      )}</h3>
      <button ref={button} type="button" aria-label={`Zoom ${label}`} aria-pressed={zoomed} onClick={() => setZoomed(!zoomed)}>
        <Thumb key={sha} exact sha256={sha} cardWidth={2048} />
        {full.src && !full.failed && (
          <img className="sheet-original" hidden={ready !== full.src} src={full.src} alt="" draggable={false}
            onLoad={() => { full.onLoad(); setReady(full.src) }} onError={full.onError} />
        )}
      </button>
    </section>
  )
}

function Focus({ name, view, character }: Props & { character: Character }) {
  const connection = useConnection()
  const store = useCanvasStore()
  const [active, setActive] = useState("default")
  const [renaming, setRenaming] = useState<string>()
  const [viewed, setViewed] = useState<Record<string, string>>({})
  const [manual, setManual] = useState(false)
  const look = character.looks.find((l) => l.id === active) ?? character.looks[0]
  const source = character.looks.find((l) => l.id === (look.sourceLookId ?? "default"))
  const hasSource = source?.takes.some((t) => t.id === (look.fromTakeId ?? source.approved))
  const picked = viewed[look.id] ?? look.approved
  const take = picked === "" ? undefined : look.takes.find((t) => t.id === picked) ?? look.takes.at(-1)
  const job = useSignal(pending(store)).get(jobKey(view, look))
  const isBase = look.id === "default"
  const save = () => void store.save(name)
  const change = (mutate: (current: Look) => Look, typing = false) =>
    update(store, view.id, editLook(look.id, mutate), typing)
  const preview = (id: string) => setViewed((v) => ({ ...v, [look.id]: id }))
  const approve = (id: string) => {
    preview(id)
    if (reservedText.test(look.takes.find((t) => t.id === id)?.description ?? "")) return void say(descriptionHelp)
    void change((current) => current.takes.some((t) => t.id === id && !reservedText.test(t.description)) ? { ...current, approved: id } : current)
  }

  function addLook() {
    let index = 1
    while (!canName(character.looks, "Look" + index, "")) index++
    const next: Look = { id: crypto.randomUUID(), name: "Look" + index, prompt: "", takes: [], sourceLookId: look.id, fromTakeId: look.approved }
    void update(store, view.id, (c) => ({ ...c, looks: [...c.looks, next] }))
    setActive(next.id)
    setManual(false)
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

  async function prepare() {
    const id = await generate(store, view, character, look, connection)
    // Completing in another tab must not change what is being previewed.
    if (id) setViewed((v) => v[look.id] && v[look.id] !== picked ? v : { ...v, [look.id]: id })
  }

  const images = character.raws.flatMap((ref, i) => {
    if (!rawPin(store, name, ref, character.rawPins?.[i])) return []
    const file = store.fileOf(ref.slice(1, -1), name)
    return file?.field === "image" && !file.absent ? [{ label: ref.slice(1, -1), sha: "sha256:" + hexOf(file.sha256), path: (file.width ?? Infinity) > 2048 ? file.path : undefined }] : []
  })

  return (
    <div className="card here focus-card has-refs character-focus" data-asset={name} data-kind="character"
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
              onClick={() => { setActive(item.id); setManual(false) }}
              onDoubleClick={() => { if (item.id !== "default") setRenaming(item.id) }}>
              {item.name}
            </button>
          ))}
          {!isBase && <button type="button" className="iconb" aria-label="Rename Look" title="Rename Look"
            onClick={() => setRenaming(look.id)}><Icon name="edit" /></button>}
          <button type="button" className="iconb" aria-label="Create Look" title="Create Look"
            onClick={addLook}><Icon name="plus" /></button>
        </div>

        {take ? (
          <>
            <div className="character-sheets" key={take.id}>
              <Sheet label="Character sheet" sha={take.body} original={images.find((i) => i.sha === take.body)?.path} />
              <Sheet label="Facial expression sheet" sha={take.face} identity={take.identity} original={images.find((i) => i.sha === take.face)?.path} />
            </div>
            <div className="character-caption">
              <label htmlFor="look-description">Description</label>
              <button type="button" className="tb" disabled={take.id === look.approved} onClick={() => approve(take.id)}>
                {take.id === look.approved ? "Approved" : "Approve take"}
              </button>
              {reservedText.test(take.description) && <span role="alert" style={{ gridColumn: "1 / -1" }}>{descriptionHelp}</span>}
              <textarea id="look-description" aria-invalid={reservedText.test(take.description)} key={take.id} value={take.description} rows={3} onBlur={save}
                onChange={(event) => {
                  const description = event.target.value
                  void change((l) => ({ ...l, takes: l.takes.map((t) => t.id === take.id ? { ...t, description } : t) }), true)
                }} />
            </div>
          </>
        ) : (
          <div className="character-draft">
            <h2>{isBase ? "Prepare Character" : look.name}</h2>
            {job ? (
              <>
                <p role="status">{job.status}</p>
                <button type="button" className="tb" onClick={() => job.abort.abort()}>Cancel</button>
              </>
            ) : (
              <>
                {isBase && <p>{images.length < character.raws.length
                  ? "Remove unavailable or non-image references before preparing. Use one clear foreground person per photo."
                  : "Drop photos here to create both sheets. Use one clear foreground person per photo."}</p>}
                {!isBase &&
                  <textarea key={look.id} aria-label="Look instructions" rows={3}
                    placeholder="Describe the new Look…"
                    value={look.prompt} onBlur={save}
                    onChange={(e) => {
                      const prompt = e.target.value
                      void change((l) => ({ ...l, prompt }), true)
                    }} />}
                {!isBase && !hasSource && <p>Approve a source take in {source?.name ?? "the starting Look"} before generating.</p>}
                <button type="button" className="tb primary"
                  disabled={isBase ? !images.length || images.length !== character.raws.length : !hasSource || !look.prompt.trim()}
                  onClick={() => void prepare()}>{isBase ? "Prepare Character" : "Generate"}</button>
                {!!images.length && <details open={manual} onToggle={(e) => setManual(e.currentTarget.open)}>
                  <summary>Use existing sheets</summary>
                  <form key={look.id} onSubmit={async (e) => {
                    e.preventDefault()
                    const data = new FormData(e.currentTarget)
                    if (["body", "face"].some((key) => !images.some((image) => image.sha === data.get(key)) || !character.raws.some((r, i) =>
                      rawPin(store, name, r, character.rawPins?.[i])?.sha256 === data.get(key)))) {
                      return say("A reference changed. Choose the sheets again.")
                    }
                    const id = crypto.randomUUID()
                    if (await appendTake(store, view, look.id, {
                      id, body: String(data.get("body")), face: String(data.get("face")), prompt: look.prompt, description: "",
                    })) preview(id)
                  }}>
                    {["body", "face"].map((sheet) => (
                      <label key={sheet}>{sheet === "body" ? "Character sheet" : "Facial expression sheet"}
                        <select required name={sheet} defaultValue="">
                          <option value="" disabled>Choose image…</option>
                          {images.map(({ label, sha }) => <option key={label} value={sha}>{label}</option>)}
                        </select>
                      </label>
                    ))}
                    <button className="tb" type="submit">Use sheets</button>
                  </form>
                </details>}
              </>
            )}
          </div>
        )}
      </main>

      <div className="here-side image-history media-history canvas-control" aria-label="Takes">
        <div className="takes canvas-control">
          <button type="button" className="take-new-btn canvas-control" aria-label="New Take"
            onClick={() => preview("")}><Icon name="plus" />{job ? "Preparing…" : "New take"}</button>
          {look.takes.map((t, i) => (
            <span key={t.id} className="take-at media-version-entry">
              <span className="variant-number" aria-hidden="true">v{i + 1}</span>
              <button type="button" data-take={i + 1} aria-label={`Take ${i + 1}`}
                aria-pressed={take?.id === t.id} aria-current={look.approved === t.id}
                title={`Take ${i + 1} · Double-click to approve`}
                className={`take ${take?.id === t.id ? "on" : ""} ${look.approved === t.id ? "approved" : ""}`}
                onClick={() => preview(t.id)} onDoubleClick={() => approve(t.id)}>
                <span className="take-thumb"><Thumb sha256={t.body} cardWidth={192} /></span>
              </button>
            </span>
          )).reverse()}
        </div>
      </div>
    </div>
  )
}

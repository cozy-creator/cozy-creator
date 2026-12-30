import { type CSSProperties, useCallback, useEffect, useId, useRef, useState, useSyncExternalStore } from "react"
import { Icon } from "../../ui/Icon"
import { Menu } from "../../ui/Menu"
import { here } from "../../ui/inPlace"
import { useSignal } from "../../ui/signal"
import type { NodeRecord } from "../CanvasStore"
import { Status } from "../card/FocusFooter"
import { useCanvasStore } from "../context"
import { FailedTakePanel } from "../FailedTakePanel"
import { FocusReferences } from "../FocusReferences"
import { TakesRail } from "../card/TakesRail"
import { BufferedImage } from "../BufferedImage"
import { FocusFrame } from "../FocusFrame"
import { Thumb } from "../Media"
import { useAssetVersions } from "../useAssetVersions"
import { nameKey } from "../names"
import type { FocusReferenceItem } from "../referenceColumn"
import { failureInView, newTakeId, shownOf, takeScope, takingOf, valueIn, watched } from "../shown"
import { projectNodeTakes } from "../takeOrder"
import { addPhotos, editLook, importRaws, removeRaw, update } from "./edit"
import { characterReferences, rawTargetNames } from "./references"
import { canName, characterOf, type Character, type Look } from "./model"
import "./CharacterFocus.css"

type Props = { name: string; view: NodeRecord }

export function CharacterFocus(props: Props) {
  const character = characterOf(valueIn(props.view, "character"))
  if (!character) return <p role="alert">This Character could not be read. Its references have been left unchanged.</p>
  return <Focus {...props} character={character} />
}

function useWatchNames(names: string[]) {
  const store = useCanvasStore()
  const key = [...new Set(names)].sort().join("\0")
  const rev = useRef(0)
  const subscribe = useCallback((listener: () => void) => {
    const on = () => {
      rev.current += 1
      listener()
    }
    const unsubs = key ? key.split("\0").map((target) => store.subscribe(target, on)) : []
    return () => unsubs.forEach((off) => off())
  }, [store, key])
  useSyncExternalStore(subscribe, () => rev.current)
}

function References({ view, refs }: { view: NodeRecord; refs: FocusReferenceItem[] }) {
  const store = useCanvasStore()
  const pick = useRef<HTMLInputElement>(null)
  const [at, setAt] = useState<{ x: number; y: number } | null>(null)
  const shut = useCallback(() => setAt(null), [])
  // The project's own pictures, but for those that are there.
  const pictures = at ? store.pictures().filter((name) => name !== view.localName && !refs.some(({ targetName }) => targetName === name)) : []
  return (
    <FocusReferences refs={refs} remove={(mention) => removeRaw(store, view.id, `<${mention}>`)}>
      <button type="button" className="tb" onClick={() => pick.current?.click()}>
        <Icon name="plus" /> Add photos
      </button>
      <button type="button" className="tb" aria-haspopup="menu" onClick={(event) => {
        const { left, bottom } = event.currentTarget.getBoundingClientRect()
        setAt({ x: left, y: bottom + 4 })
      }}>
        <Icon name="plus" /> From this project
      </button>
      {at && (
        <Menu x={at.x} y={at.y} label="Pictures of this project" close={shut}>
          {pictures.map((name) => (
            <button key={name} type="button" role="menuitem" onClick={() => { shut(); addPhotos(store, view.id, [name]) }}>
              <span className="menu-picture"><Thumb sha256={shownOf(store.get(name)!)!.sha256} cardWidth={64} /></span>
              <span>{name}</span>
            </button>
          ))}
          {!pictures.length && <p className="muted">There's no other picture in this project.</p>}
        </Menu>
      )}
      <input hidden ref={pick} aria-label="Character files" type="file" multiple accept="image/*"
        onChange={(event) => {
          const files = Array.from(event.currentTarget.files ?? [])
          if (files.length) importRaws(store, view, files)
          event.currentTarget.value = ""
        }} />
    </FocusReferences>
  )
}

function Sheet({ label, sha, path, knownPixels, defaultAspect, neighbors, neighborPaths, active, activate }: {
  label: string
  sha: string
  path?: string
  knownPixels?: { width: number; height: number }
  defaultAspect: number
  neighbors: string[]
  neighborPaths: Record<string, string>
  active: boolean
  activate(): void
}) {
  const [measured, setMeasured] = useState<{ sha: string; size: { width: number; height: number } }>()
  const pixels = (measured?.sha === sha ? measured.size : undefined) ?? knownPixels ?? measured?.size
  const aspect = pixels && pixels.width > 0 && pixels.height > 0 ? pixels.width / pixels.height : defaultAspect
  return (
    <section
      className="character-sheet canvas-control"
      data-looked-at=""
      data-active={active || undefined}
      aria-label={label}
      style={{ "--sheet-aspect": String(aspect) } as CSSProperties}
      onPointerDownCapture={activate}
      onFocusCapture={activate}
      onWheelCapture={(event) => {
        if (event.ctrlKey || event.metaKey) activate()
      }}
      onContextMenuCapture={activate}
    >
      <h3>{label}</h3>
      <FocusFrame aspect={aspect} pixels={pixels} active={active} wheelZoom="modifier">
        <BufferedImage
          sha256={sha}
          originalPath={path}
          neighbors={neighbors}
          neighborPaths={neighborPaths}
          onSize={(_, size) => setMeasured({ sha, size })}
        />
      </FocusFrame>
    </section>
  )
}

function Focus({ name, view, character }: Props & { character: Character }) {
  const store = useCanvasStore()
  useSignal(store.names)
  useWatchNames(rawTargetNames(store, name, character))
  const refs = characterReferences(store, name, character)
  const descriptionId = useId()
  const setDraft = (value: boolean) =>
    store.patchUi(name, { characterDraft: value, ...(value ? { viewed: undefined } : {}) })
  const setActive = (id: string) => {
    store.clearWatch(name)
    store.patchUi(name, { characterLook: id, viewed: undefined, characterPreview: undefined, characterDraft: false })
  }
  const [renaming, setRenaming] = useState<string>()
  const draft = Boolean(view.ui.characterDraft)
  const { look: activeLook, take, selected, versions } = takeScope(view)
  const look = activeLook ?? character.looks[0]
  const source = character.looks.find((l) => l.id === (look.sourceLookId ?? "default"))
  const hasSource = source?.takes.some((t) => t.id === (look.fromTakeId ?? source.approved))
  const sheet = view.ui.characterSheet ?? "body"
  const setSheet = (next: "body" | "face") => {
    if (sheet !== next) store.patchUi(name, { characterSheet: next })
  }
  const shownNumber = shownOf(view)?.number
  const unseen = view.asset?.unseen
  useEffect(() => {
    if (shownNumber !== undefined && unseen?.includes(shownNumber)) store.markSeen(name, shownNumber)
  }, [store, name, shownNumber, unseen])

  const row = versions.find((v) => take && v.id === take.id)
  const missingSynchronousPath = Boolean(
    take &&
      ((row?.main?.sha256 !== take.body || row.main.absent) ||
        (row?.face?.sha256 !== take.face || row.face.absent)),
  )
  const { data } = useAssetVersions(name, view, take?.body, missingSynchronousPath)
  // Prefer synchronous paths from VersionPrefix; fall back to full version history if needed.
  const originals = [...Object.values(view.asset?.files ?? {}), ...(data?.versions.flatMap((v) => Object.values(v.files)) ?? [])]
  const fallbackPath = (sha: string) => originals.find((file) => file.sha256 === sha && !file.absent)?.path
  const bodyNeighborPaths: Record<string, string> = {}
  const faceNeighborPaths: Record<string, string> = {}
  const bodyNeighbors: string[] = []
  const faceNeighbors: string[] = []
  for (const v of versions) {
    if (v.main && !v.main.absent) {
      bodyNeighborPaths[v.main.sha256] = v.main.path
      if (take && v.main.sha256 !== take.body) bodyNeighbors.push(v.main.sha256)
    }
    if (v.face && !v.face.absent) {
      faceNeighborPaths[v.face.sha256] = v.face.path
      if (take && v.face.sha256 !== take.face) faceNeighbors.push(v.face.sha256)
    }
  }
  const bodyMain = take && row?.main && row.main.sha256 === take.body && !row.main.absent ? row.main : undefined
  const faceMain = take && row?.face && row.face.sha256 === take.face && !row.face.absent ? row.face : undefined
  const bodyPath = bodyMain?.path ?? (take ? fallbackPath(take.body) : undefined)
  const facePath = faceMain?.path ?? (take ? fallbackPath(take.face) : undefined)
  const bodyKnownPixels = bodyMain?.width && bodyMain.height ? { width: bodyMain.width, height: bodyMain.height } : undefined
  const faceKnownPixels = faceMain?.width && faceMain.height ? { width: faceMain.width, height: faceMain.height } : undefined

  const current = take && selected === take
  const caption = (current && look.description !== undefined ? look.description : take?.description) ?? ""
  const invalidCaption = /[<>\[\]]/.test(caption)
  const failedTake = failureInView(view, Boolean(take))
  const watch = watched(view)
  const watchingPending = Boolean(watch && watch.number === undefined)
  const waiting = Boolean(view.ui.waiting)
  const isBase = look.id === "default"
  const canPrepare = isBase
    ? refs.length > 0 && refs.every((ref) => !ref.missing && Boolean(ref.sha256))
    : Boolean(hasSource && look.prompt.trim())
  const madeFromIt = character.looks.find((other) => other.sourceLookId === look.id)
  const making = takingOf(view).some((taking) => (taking.characterLook ?? "default") === look.id)
  const save = () => void store.save(name)
  const change = (mutate: (current: Look) => Look, typing = false) =>
    update(store, view.id, editLook(look.id, mutate), typing)

  function prepare() {
    if (waiting || !canPrepare) return
    // Calcifer attaches the result to the project even after this page is gone.
    store.run(name, { characterLook: look.id, take: newTakeId() })
  }

  function addLook() {
    if (!selected) return
    let index = 1
    while (!canName(character.looks, "Look" + index, "")) index++
    const next: Look = { id: crypto.randomUUID(), name: "Look" + index, prompt: "", takes: [], sourceLookId: look.id, fromTakeId: selected.id }
    void update(store, view.id, (c) => ({ ...c, looks: [...c.looks, next] }))
    setActive(next.id)
    setRenaming(next.id)
  }

  function rename(value: string) {
    setRenaming(undefined)
    if (look.name === value) return
    if (!canName(character.looks, value, look.id)) {
      here("Choose an unused Look name with at least one letter. Use letters, digits, underscores or hyphens.")
      return
    }
    void change((l) => {
      const aliases = [...new Set([...(l.aliases ?? []), l.name])].filter((alias) => nameKey(alias) !== nameKey(value))
      return { ...l, name: value, aliases }
    })
  }

  const rail = projectNodeTakes(view).hasTakes

  return (
    <div className={`card here focus-card has-refs character-focus${!rail ? " has-no-takes" : ""}`} data-asset={name} data-kind="character">
      <References view={view} refs={refs} />

      <main className="character-main canvas-control">
        {(selected || character.looks.length > 1) && <div className="character-tabs" role="tablist" aria-label="Looks">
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
              onClick={() => setActive(item.id)}
              onDoubleClick={() => { if (item.id !== "default") setRenaming(item.id) }}
              onKeyDown={(e) => {
                if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return
                e.preventDefault()
                e.stopPropagation()
                const idx = character.looks.indexOf(item)
                const nextIdx = (idx + (e.key === "ArrowRight" ? 1 : -1) + character.looks.length) % character.looks.length
                setActive(character.looks[nextIdx].id)
                const tablist = e.currentTarget.parentElement
                requestAnimationFrame(() => tablist?.querySelectorAll<HTMLElement>("[role=tab]")[nextIdx]?.focus())
              }}>
              {item.name}
            </button>
          ))}
          {!isBase && <button type="button" className="iconb" aria-label="Rename Look" title="Rename Look"
            onClick={() => setRenaming(look.id)}><Icon name="edit" /></button>}
          {!isBase && <button type="button" className="iconb" aria-label="Delete Look" disabled={Boolean(madeFromIt) || making}
            title={madeFromIt ? `${madeFromIt.name} is made from it` : making ? "It's being made" : "Delete Look"}
            onClick={() => store.dropLook(name, look.id)}><Icon name="trash" /></button>}
          {selected && <button type="button" className="tb" title="The same person in other clothes" onClick={addLook}><Icon name="plus" />New look</button>}
        </div>}

        {failedTake && !draft && !watchingPending && view.asset ? (
          <>
            <FailedTakePanel name={name} asset={view.asset} version={failedTake} onEditDraft={() => setDraft(true)} editLabel={isBase ? "Change photos" : undefined} />
            <Status name={name} view={view} />
          </>
        ) : take && !draft && !watchingPending ? (
          <div className="character-scroll">
            <div className="character-sheets">
              <Sheet
                label="Character sheet"
                sha={take.body}
                path={bodyPath}
                knownPixels={bodyKnownPixels}
                defaultAspect={1}
                neighbors={bodyNeighbors}
                neighborPaths={bodyNeighborPaths}
                active={sheet === "body"}
                activate={() => setSheet("body")}
              />
              <Sheet
                label="Facial expression sheet"
                sha={take.face}
                path={facePath}
                knownPixels={faceKnownPixels}
                defaultAspect={2}
                neighbors={faceNeighbors}
                neighborPaths={faceNeighborPaths}
                active={sheet === "face"}
                activate={() => setSheet("face")}
              />
            </div>
            <div className="character-caption">
              <label htmlFor={descriptionId}>Description</label>
              {!current && (
                <button type="button" className="tb" onClick={() => {
                  const number = versions.find((v) => v.id === take.id)?.number
                  if (number !== undefined) store.toggleApproved(name, number)
                }}>Use these sheets</button>
              )}
              {invalidCaption && <span role="alert">Use plain text without brackets.</span>}
              <textarea id={descriptionId} aria-invalid={invalidCaption} key={take.id} value={caption} rows={3}
                readOnly={!current} onBlur={save} onChange={(event) => {
                  const description = event.target.value
                  void change((l) => l.approved === take.id ? { ...l, description } : l, true)
                }} />
              <Status name={name} view={view} />
            </div>
          </div>
        ) : watchingPending && !draft ? (
          <div className="character-draft"><Status name={name} view={view} /></div>
        ) : (
          <div className="character-draft">
            {!isBase && <h2>{look.name}</h2>}
            {isBase ? <p>Add photos that show one person alone. Two sheets are made from them, one of the whole figure and one of the face, so that this person looks the same wherever you mention them.</p> : (
              <textarea key={look.id} aria-label="Look instructions" rows={3}
                placeholder="Describe the new Look…" value={look.prompt} onBlur={save}
                onKeyDown={(e) => {
                  if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && !waiting && canPrepare) {
                    e.preventDefault()
                    prepare()
                  }
                }}
                onChange={(e) => {
                  const prompt = e.target.value
                  void change((l) => ({ ...l, prompt }), true)
                }} />
            )}
            {!isBase && !hasSource && <p>Select a take in {source?.name ?? "the starting Look"} first.</p>}
            <Status name={name} view={view} />
            {!waiting && (
              <button type="button" className="tb primary"
                disabled={!canPrepare}
                onClick={prepare}>{isBase ? "Prepare Character" : "Render"}</button>
            )}
            {take && (
              <button className="tb" type="button" onClick={() => {
                store.clearWatch(name)
                store.patchUi(name, { characterDraft: false, viewed: undefined })
              }}>Back to sheets</button>
            )}
          </div>
        )}
      </main>

      {rail && (
        <TakesRail
          view={view}
          name={name}
          width={192}
          newTake={() => {
            store.clearWatch(name)
            store.patchUi(name, { characterDraft: true, viewed: undefined })
          }}
        />
      )}
    </div>
  )
}

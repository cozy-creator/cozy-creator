import type { Connection } from "../../app/Connection"
import { say } from "../../ui/notes"
import { type Signal, signal } from "../../ui/signal"
import type { CanvasStore, NodeRecord } from "../CanvasStore"
import { landedOf } from "../state"
import { valueIn } from "../shown"
import { characterOf, type Character, type CharacterTake, type Look } from "./model"
import { prepareCharacter } from "./prepare"
import { rawPin } from "./references"

type Change = (character: Character) => Character

/** Read at mutation time so an import or generation finishing later can never save the old tab's state. */
export function update(store: CanvasStore, id: NodeRecord["id"], change: Change, typing = false): Promise<boolean> {
  const view = store.getById(id)
  const old = characterOf(valueIn(view, "character"))
  if (!view || !old || !store.active) return Promise.resolve(false)
  const value = change(old)
  if (old === value) return Promise.resolve(false)
  if (!typing) return store.setField(view.localName, "character", value)
  store.setDraft(view.localName, "character", value)
  return Promise.resolve(true)
}

export function editLook(id: string, change: (look: Look) => Look): Change {
  return (character) => {
    const index = character.looks.findIndex((look) => look.id === id)
    if (index < 0) return character
    const looks = [...character.looks]
    looks[index] = change(looks[index])
    return { ...character, looks }
  }
}

// Placer can deliver the new file before its numbered take reaches Canvas.
function imageRaw(store: CanvasStore, name: string, raw: string) {
  const mention = raw.slice(1, -1)
  const file = store.fileOf(mention, name)
  if (file) return file.field === "image"
  const ref = store.mentionOf(mention, name)
  return ref?.number === 1 && landedOf(store.get(ref.name))?.field === "image"
}

export function addRaw(store: CanvasStore, id: NodeRecord["id"], ref: string) {
  const name = store.getById(id)?.localName
  if (!name) return
  const pin = rawPin(store, name, ref)
  if (!pin) return void say("Reference unavailable. Choose a saved take.")
  if (!imageRaw(store, name, ref)) return void say("Choose a photo with one clear foreground person.")
  void update(store, id, (c) => {
    if (c.raws.includes(ref)) return c
    const pins = c.raws.map((r, i) => c.rawPins?.[i] ?? rawPin(store, name, r) ?? null)
    return { ...c, raws: [...c.raws, ref], rawPins: [...pins, pin] }
  })
}

export function removeRaw(store: CanvasStore, id: NodeRecord["id"], ref: string) {
  void update(store, id, (c) => {
    const index = c.raws.indexOf(ref)
    if (index < 0) return c
    const raws = c.raws.filter((_, i) => i !== index)
    return c.rawPins ? { ...c, raws, rawPins: c.rawPins.filter((_, i) => i !== index) } : { ...c, raws }
  })
}

export function importRaws(store: CanvasStore, view: NodeRecord, files: File[]) {
  const valid = files.filter((f) => f.type.startsWith("image/"))
  if (valid.length !== files.length) say("Only images can be added. Use one clear foreground person per photo.")
  if (!valid.length) return
  // Placer imports each file as a new project node whose first take is the imported file.
  store.ports.placeFiles(valid, (source) => addRaw(store, view.id, `<${source}.1>`), view.localName)
}

export function appendTake(store: CanvasStore, view: NodeRecord, lookId: string, take: CharacterTake) {
  return update(store, view.id, editLook(lookId, (l) => ({ ...l, takes: [...l.takes, take] })))
}

interface Job {
  status: string
  abort: AbortController
}

// A Look can be preparing while the editor visits another tab or exits Focus entirely.
const sessions = new WeakMap<CanvasStore, Signal<ReadonlyMap<string, Job>>>()
export function pending(store: CanvasStore) {
  let jobs = sessions.get(store)
  if (!jobs) {
    jobs = signal<ReadonlyMap<string, Job>>(new Map())
    sessions.set(store, jobs)
  }
  return jobs
}

export const jobKey = (view: NodeRecord, look: Look) => JSON.stringify([view.id, look.id])

// Compare the inputs that actually generate this Look. A source can change
// under the same name and take number. A named Look instead uses a saved take.
function sourceKey(store: CanvasStore, view: NodeRecord, c: Character, look: Look) {
  if (look.id !== "default") {
    const parent = c.looks.find((item) => item.id === look.sourceLookId)
    const from = parent?.takes.find((take) => take.id === (look.fromTakeId ?? parent.approved))
    if (!from) throw new Error("Approve a source Look first.")
    return JSON.stringify([look.prompt, parent?.id, from.id, from.face, from.identity, from.body, from.sources, from.evidence])
  }
  const pins = c.raws.map((raw, i) => {
    const pin = rawPin(store, view.localName, raw, c.rawPins?.[i])
    if (!pin) throw new Error("Reference missing or replaced. Remove and re-add " + raw)
    if (!imageRaw(store, view.localName, raw)) throw new Error("Remove the non-image reference " + raw + " before preparing this Character.")
    return pin
  })
  return JSON.stringify([look.prompt, pins])
}

export async function generate(store: CanvasStore, view: NodeRecord, character: Character, look: Look, connection: Connection) {
  const jobs = pending(store)
  const key = jobKey(view, look)
  if (jobs.get().has(key)) return
  const abort = new AbortController()
  const cancel = AbortSignal.any([store.signal, abort.signal])
  const status = (message: string) => jobs.set(new Map(jobs.get()).set(key, { status: message, abort }))
  status("Preparing…")
  try {
    const expected = sourceKey(store, view, character, look)
    const check = () => {
      const live = store.getById(view.id)
      const current = characterOf(valueIn(live, "character"))
      const target = current?.looks.find((item) => item.id === look.id)
      if (!live || !current || !target || expected !== sourceKey(store, live, current, target)) {
        throw new Error("Character sources or instructions changed. Try again.")
      }
      return { live, current, target }
    }
    if (!(await store.save(view.localName))) return
    cancel.throwIfAborted()
    const { live, current, target } = check()
    const result = await prepareCharacter(store, live.localName, current, target, status, cancel, connection)
    cancel.throwIfAborted()
    check()
    if (await appendTake(store, view, look.id, result)) return result.id
  } catch (error) {
    if (!cancel.aborted) say(`Could not prepare ${look.name}`, error)
  } finally {
    const remaining = new Map(jobs.get())
    remaining.delete(key)
    jobs.set(remaining)
  }
}

import type { Connection } from "../../app/Connection"
import { say } from "../../ui/notes"
import { type Signal, signal } from "../../ui/signal"
import type { CanvasStore, NodeRecord } from "../CanvasStore"
import { valueIn } from "../shown"
import { characterOf, type Character, type CharacterTake, type Look } from "./model"
import { prepareCharacter } from "./prepare"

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

export function addRaw(store: CanvasStore, id: NodeRecord["id"], ref: string) {
  void update(store, id, (c) => c.raws.includes(ref) ? c : { ...c, raws: [...c.raws, ref] })
}

export function importRaws(store: CanvasStore, view: NodeRecord, files: File[]) {
  const valid = files.filter((f) => /^(image|video|audio)\//.test(f.type))
  if (!valid.length) return void say("Choose an image, video or audio file")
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

export async function generate(store: CanvasStore, view: NodeRecord, character: Character, look: Look, connection: Connection) {
  const jobs = pending(store)
  const key = jobKey(view, look)
  if (jobs.get().has(key)) return
  const abort = new AbortController()
  const cancel = AbortSignal.any([store.signal, abort.signal])
  const status = (message: string) => jobs.set(new Map(jobs.get()).set(key, { status: message, abort }))
  status("Preparing…")
  try {
    if (!(await store.save(view.localName))) return
    cancel.throwIfAborted()
    const result = await prepareCharacter(store, view.localName, character, look, status, cancel, connection)
    cancel.throwIfAborted()
    const current = characterOf(valueIn(store.getById(view.id), "character"))
    const target = current?.looks.find((item) => item.id === look.id)
    if (!current || !target || target.prompt !== look.prompt || JSON.stringify(current.raws) !== JSON.stringify(character.raws)) {
      say("Character sources or instructions changed. The previous result was left out.")
      return
    }
    if (await appendTake(store, view, look.id, result)) return result.id
  } catch (error) {
    if (!cancel.aborted) say(`Could not prepare ${look.name}`, error)
  } finally {
    const remaining = new Map(jobs.get())
    remaining.delete(key)
    jobs.set(remaining)
  }
}

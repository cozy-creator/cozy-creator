import { say } from "../../ui/notes"
import type { CanvasStore, NodeRecord } from "../CanvasStore"
import { shownOf, valueIn } from "../shown"
import { characterOf, type Character, type Look } from "./model"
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

/** Pin the displayed take of each dropped photo in one undoable edit. A take
 * dragged from Focus or just placed from disk already has an explicit number. */
export function addPhotos(store: CanvasStore, id: NodeRecord["id"], sources: string[]) {
  const target = store.getById(id)
  if (!target) return
  void update(store, id, (c) => {
    const raws = [...c.raws]
    const rawPins = [...c.rawPins]
    for (const source of sources) {
      const mention = store.mentionOf(source, target.localName)
      const node = mention && store.get(mention.name)
      const number = mention?.number ?? (node && shownOf(node)?.number)
      const raw = node && number && `<${node.localName}.${number}>`
      const pin = raw && !node.asset?.fields?.character && rawPin(store, target.localName, raw)
      if (!raw || !pin) {
        say("Choose a saved photo of one person.")
        return c
      }
      if (raws.includes(raw) || rawPins.some((p) => p.sha256 === pin.sha256)) continue
      if (raws.length >= 16) {
        say("Use up to 16 photos per Character.")
        return c
      }
      raws.push(raw)
      rawPins.push(pin)
    }
    return raws.length === c.raws.length ? c : { ...c, raws, rawPins }
  })
}

export function removeRaw(store: CanvasStore, id: NodeRecord["id"], ref: string) {
  void update(store, id, (c) => {
    const index = c.raws.indexOf(ref)
    if (index < 0) return c
    const raws = c.raws.filter((_, i) => i !== index)
    return { ...c, raws, rawPins: c.rawPins.filter((_, i) => i !== index) }
  })
}

export function importRaws(store: CanvasStore, view: NodeRecord, files: File[]) {
  const valid = files.filter((f) => f.type.startsWith("image/"))
  if (valid.length !== files.length) say("Only images can be added. Use one clear foreground person per photo.")
  if (!valid.length) return
  const room = 16 - (characterOf(valueIn(view, "character"))?.raws.length ?? 0)
  if (valid.length > room) return say("Use up to 16 photos per Character.")
  // Placer imports each file as a new project node whose first take is the imported file.
  store.ports.placeFiles(valid, (source) => addPhotos(store, view.id, [`${source}.1`]), view.localName)
}

import { say } from "../../ui/notes"
import type { CanvasStore, NodeRecord } from "../CanvasStore"
import { selectedOf, valueIn } from "../shown"
import { landedOf, placingOf } from "../state"
import { characterOf, type Character, type Look } from "./model"
import { rawMentionKey, rawPin } from "./references"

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

/** Add dropped photos in one undoable edit following normal Cozy mention convention:
 * dragging a node stores `<Node>` (unpinned, follows its selected take), while dragging
 * a specific take or importing from disk stores `<Node.N>` (pinned). */
export function addPhotos(store: CanvasStore, id: NodeRecord["id"], sources: string[]) {
  const target = store.getById(id)
  if (!target) return
  void update(store, id, (c) => {
    const raws = [...c.raws]
    const rawPins = [...c.rawPins]
    const seen = new Set(raws.map(rawMentionKey))
    for (const source of sources) {
      const mention = store.mentionOf(source, target.localName)
      const node = mention && store.get(mention.name)
      if (!mention || !node || node.id === target.id || node.asset?.fields?.character) {
        say("Choose a saved photo of one person.")
        return c
      }
      if (mention.number !== undefined) {
        const raw = `<${node.localName}.${mention.number}>`
        const pin = rawPin(store, target.localName, raw)
        if (!pin) {
          say("Choose a saved photo of one person.")
          return c
        }
        const key = rawMentionKey(raw)
        if (seen.has(key)) continue
        if (raws.length >= 16) {
          say("Use up to 16 photos per Character.")
          return c
        }
        seen.add(key)
        raws.push(raw)
        rawPins.push(pin)
      } else {
        const shown = selectedOf(node)
        const hasPhoto = Boolean(shown && shown.field === "image" && !shown.absent)
        const isImageNode = (node.asset?.kind ?? landedOf(node)?.field) === "image"
        if (!isImageNode || (!hasPhoto && !node.asset?.tool && !placingOf(node))) {
          say("Choose a saved photo of one person.")
          return c
        }
        const raw = `<${node.localName}>`
        const key = rawMentionKey(raw)
        if (seen.has(key)) continue
        if (raws.length >= 16) {
          say("Use up to 16 photos per Character.")
          return c
        }
        seen.add(key)
        raws.push(raw)
        rawPins.push(null)
      }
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
  store.ports.placeFiles(valid, { saved: (name) => addPhotos(store, view.id, [`${name}.1`]) }, view.localName)
}

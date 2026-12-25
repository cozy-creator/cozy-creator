import { nameKey } from "../names"

export interface CharacterTake {
  id: string
  /** Project image digests. A take pins both sheets together. */
  body: string
  face: string
  sources?: string[]
  runIds?: string[]
  description: string
  prompt: string
}

export interface Look {
  id: string
  name: string
  aliases?: string[]
  sourceLookId?: string
  fromTakeId?: string
  prompt: string
  takes: CharacterTake[]
  approved?: string
  /** User edits belong to the Look. Historical takes retain the generated caption. */
  description?: string
}

// Aligned by position with raws so a project rename can update the mention
// without changing the original media. Never follow a replacement photo.
export interface RawPin {
  sha256: string
  takeId?: string
}

export interface Character {
  raws: string[]
  rawPins: RawPin[]
  looks: Look[]
}

export const initialCharacter = (): Character => ({
  raws: [],
  rawPins: [],
  looks: [{ id: "default", name: "Default", prompt: "", takes: [] }],
})

const digest = (s: unknown) => typeof s === "string" && /^sha256:[a-f0-9]{64}$/.test(s)

export function characterOf(value: unknown): Character | undefined {
  if (!value || typeof value !== "object") return
  const { raws, rawPins, looks } = value as Character
  if (!Array.isArray(raws) || !raws.every((raw) => typeof raw === "string")) return
  if (!Array.isArray(rawPins) || rawPins.length !== raws.length
    || !rawPins.every((p) => p && digest(p.sha256) && (p.takeId === undefined || typeof p.takeId === "string"))) return
  if (!Array.isArray(looks) || looks[0]?.id !== "default") return
  if (!looks.every((look) => look && typeof look.id === "string" && typeof look.name === "string"
    && (!look.aliases || (Array.isArray(look.aliases) && look.aliases.every((name) => typeof name === "string")))
    && (look.description === undefined || typeof look.description === "string")
    && typeof look.prompt === "string" && Array.isArray(look.takes)
    && look.takes.every((take) => take && typeof take.id === "string" && digest(take.body)
      && digest(take.face) && typeof take.description === "string" && typeof take.prompt === "string"))) return
  return { raws, rawPins, looks }
}

const reserved = new Set(["image", "video", "audio", "file", "cleaned", "default"])

export function canName(looks: Look[], name: string, id: string): boolean {
  const key = nameKey(name)
  return /^[\p{Alphabetic}\p{N}_-]+$/u.test(name) && /\p{Alphabetic}/u.test(name) && !reserved.has(key)
    && !looks.some((other) => other.id !== id && [other.name, ...other.aliases ?? []].some((n) => nameKey(n) === key))
}

export function resolveLook(character: Character, suffix: string): Look | undefined {
  const key = nameKey(suffix)
  return character.looks.find((look) => [look.name, ...look.aliases ?? []].some((n) => nameKey(n) === key))
}

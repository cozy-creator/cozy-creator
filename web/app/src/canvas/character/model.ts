import { nameKey } from "../names"

export interface CharacterTake {
  id: string
  /** Project image digests. A take pins both sheets together. */
  body: string
  face: string
  evidence?: import("./references").ViewEvidence[]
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
}

export interface Character {
  raws: string[]
  looks: Look[]
}

export const initialCharacter = (): Character => ({
  raws: [],
  looks: [{ id: "default", name: "Default", prompt: "", takes: [] }],
})

export function characterOf(value: unknown): Character | undefined {
  if (!value || typeof value !== "object") return
  const { raws, looks } = value as Character
  if (!Array.isArray(raws) || !raws.every((raw) => typeof raw === "string")) return
  if (!Array.isArray(looks) || looks[0]?.id !== "default") return
  if (!looks.every((look) => look && typeof look.id === "string" && typeof look.name === "string"
    && (!look.aliases || (Array.isArray(look.aliases) && look.aliases.every((name) => typeof name === "string")))
    && typeof look.prompt === "string" && Array.isArray(look.takes)
    && look.takes.every((take) => take && typeof take.id === "string" && typeof take.body === "string"
      && typeof take.face === "string" && typeof take.description === "string" && typeof take.prompt === "string"))) return
  return { raws, looks }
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

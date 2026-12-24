import { nameKey } from "../names"

export interface CharacterTake {
  id: string
  /** Project image digests. A take pins both sheets together. */
  body: string
  face: string
  /** Source head crop. When absent, a manually supplied face is the identity. */
  identity?: string
  evidence?: unknown[]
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

// Aligned by position with raws so a project rename can update the mention
// without changing the original media. Older unpinned entries may be null.
export interface RawPin {
  sha256: string
  takeId?: string
}

export interface Character {
  raws: string[]
  rawPins?: (RawPin | null)[]
  looks: Look[]
}

export const initialCharacter = (): Character => ({
  raws: [],
  looks: [{ id: "default", name: "Default", prompt: "", takes: [] }],
})

export function characterOf(value: unknown): Character | undefined {
  if (!value || typeof value !== "object") return
  const { raws, rawPins, looks } = value as Character
  if (!Array.isArray(raws) || !raws.every((raw) => typeof raw === "string")) return
  if (rawPins !== undefined && (!Array.isArray(rawPins) || rawPins.length !== raws.length
    || !rawPins.every((p) => p === null || (p && typeof p.sha256 === "string"
      && /^sha256:[a-f0-9]{64}$/.test(p.sha256) && (p.takeId === undefined || typeof p.takeId === "string"))))) return
  if (!Array.isArray(looks) || looks[0]?.id !== "default") return
  if (!looks.every((look) => look && typeof look.id === "string" && typeof look.name === "string"
    && (!look.aliases || (Array.isArray(look.aliases) && look.aliases.every((name) => typeof name === "string")))
    && typeof look.prompt === "string" && Array.isArray(look.takes)
    && look.takes.every((take) => take && typeof take.id === "string" && typeof take.body === "string"
      && (take.identity === undefined || (typeof take.identity === "string" && /^sha256:[a-f0-9]{64}$/.test(take.identity)))
      && typeof take.face === "string" && typeof take.description === "string" && typeof take.prompt === "string"))) return
  return rawPins ? { raws, rawPins, looks } : { raws, looks }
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

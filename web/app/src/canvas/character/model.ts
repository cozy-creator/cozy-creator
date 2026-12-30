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
  /** On its way out, till Calcifer has taken it off the list. */
  deleted?: boolean
  /** User edits belong to the Look. Historical takes retain the generated caption. */
  description?: string
}

// Optional pin aligned by position with raws. Pinned `<Node.N>` refs retain their
// original media digest even if the source node is deleted; unpinned `<Node>` refs
// store `null` and dynamically follow the source node's currently selected take.
export interface RawPin {
  sha256: string
  takeId?: string
}

export interface Character {
  raws: string[]
  rawPins: (RawPin | null)[]
  looks: Look[]
}

export const initialCharacter = (): Character => ({
  raws: [],
  rawPins: [],
  looks: [{ id: "default", name: "Default", prompt: "", takes: [] }],
})

const digest = (s: unknown) => typeof s === "string" && /^sha256:[a-f0-9]{64}$/.test(s)
const isRawPin = (p: unknown): p is RawPin =>
  Boolean(p && typeof p === "object" && digest((p as RawPin).sha256)
    && ((p as RawPin).takeId === undefined || typeof (p as RawPin).takeId === "string"))

export function characterOf(value: unknown): Character | undefined {
  if (!value || typeof value !== "object") return
  const { raws, rawPins, looks } = value as { raws?: unknown; rawPins?: unknown; looks?: unknown }
  if (!Array.isArray(raws) || !raws.every((raw) => typeof raw === "string")) return
  let normalizedPins: (RawPin | null)[]
  if (rawPins === undefined || rawPins === null) {
    normalizedPins = raws.map(() => null)
  } else {
    if (!Array.isArray(rawPins) || rawPins.length !== raws.length
      || !rawPins.every((p) => p === null || isRawPin(p))) return
    normalizedPins = rawPins as (RawPin | null)[]
  }
  if (!Array.isArray(looks) || (looks[0] as Look | undefined)?.id !== "default") return
  if (!looks.every((look) => look && typeof look === "object"
    && typeof (look as Look).id === "string" && typeof (look as Look).name === "string"
    && (!(look as Look).aliases || (Array.isArray((look as Look).aliases) && (look as Look).aliases!.every((name) => typeof name === "string")))
    && ((look as Look).description === undefined || typeof (look as Look).description === "string")
    && typeof (look as Look).prompt === "string" && Array.isArray((look as Look).takes)
    && (look as Look).takes.every((take) => take && typeof take === "object" && typeof take.id === "string" && digest(take.body)
      && digest(take.face) && typeof take.description === "string" && typeof take.prompt === "string"))) return
  return { raws, rawPins: normalizedPins, looks: (looks as Look[]).filter((look) => !look.deleted) }
}

const reserved = new Set(["image", "video", "audio", "file", "cleaned", "default", "body", "face"])

export function canName(looks: Look[], name: string, id: string): boolean {
  const key = nameKey(name)
  return /^[\p{Alphabetic}\p{N}_-]+$/u.test(name) && /\p{Alphabetic}/u.test(name) && !reserved.has(key)
    && !looks.some((other) => other.id !== id && [other.name, ...other.aliases ?? []].some((n) => nameKey(n) === key))
}

export function resolveLook(character: Character, suffix: string): Look | undefined {
  const key = nameKey(suffix)
  return character.looks.find((look) => [look.name, ...look.aliases ?? []].some((n) => nameKey(n) === key))
}

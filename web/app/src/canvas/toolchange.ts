import type { Asset, Tool, ToolField } from "../api/calcifer"
import { addOnsOf, type Carried, modelsOf, takenOff, wordOf } from "./checkpoints"
import { CHARACTER_TOOL, fromFields, mainText, OWN, startingFields, TEXT_TOOL } from "./controls"
import { angleOf, baseOf, framePointOf, isEditMention, mentionRoleOf, stripRolePrefix } from "./ranges"
import { madeHere, toolName } from "./shown"
import { indefiniteArticle, isEditPlate, mentionsIn, mentionsSaid, rowsIn, textsIn } from "./text"
import { toolFitsNode } from "./palette"
import { isAutoTool } from "./autoRoute"
import { FIELD, timelineTool } from "./timeline/opens"

// What a tool going on, off or swapped does to a box, worked out here so the box shows it at once. Calcifer does the same to the file (`with_tool`). A tool coming
// off takes its fields and what they held with it (Paul, 11-06), and Undo puts them back; its pictures, takes, approval and description stay. This holds no state.

type Fields = Record<string, unknown>

/** One step and the way back from it. */
export interface ToolStep {
  /** What the box shows now. */
  row: Partial<Asset>
  /** What's sent: `tool`, `""` taking it off, and the fields that go with it. */
  tool: string
  fields: Fields
  /** The step that undoes this. */
  back: { row: Partial<Asset>; tool: string; fields: Fields }
  /** What it can't take, in words. */
  lost: string[]
}

const LEGACY_H3_FIELDS = ["summary", "beats", "soundscape", "music"] as const
const LEGACY_H3_SET: ReadonlySet<string> = new Set(LEGACY_H3_FIELDS)
const H3_HEADERS = new Set([
  "subject_definitions", "summary", "retention_analysis", "detailed_description",
  "overall_soundscape", "non_diegetic_music", "integrated_multimodal_description",
])

const asObj = (value: unknown): Record<string, unknown> | null =>
  value && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : null
const promptTextOf = (value: unknown): string => {
  if (typeof value === "string") return value.trim()
  const text = asObj(value)?.text
  return typeof text === "string" ? text.trim() : ""
}
const promptRefsOf = (value: unknown): unknown[] => {
  const refs = asObj(value)?.references
  return Array.isArray(refs) ? refs : []
}
const hasPromptContent = (value: unknown): boolean => promptTextOf(value) !== "" || promptRefsOf(value).length > 0

function canonicalKey(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonicalKey).join(",")}]`
  const obj = asObj(value)
  if (!obj) return JSON.stringify(value)
  return `{${Object.entries(obj).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)).map(([k, v]) => `${JSON.stringify(k)}:${canonicalKey(v)}`).join(",")}}`
}

function appendUniqueRefs(into: unknown[], items: readonly unknown[]): void {
  const seen = new Set(into.map(canonicalKey))
  for (const item of items) {
    const key = canonicalKey(item)
    if (!seen.has(key)) { seen.add(key); into.push(item) }
  }
}

function mergePromptValues(existing: unknown, incomingText: string, incomingRefs: readonly unknown[]): unknown {
  const existingText = promptTextOf(existing)
  const refs: unknown[] = []
  appendUniqueRefs(refs, promptRefsOf(existing))
  appendUniqueRefs(refs, incomingRefs)
  const incoming = incomingText.trim()
  const merged = !existingText ? incoming : !incoming || incoming === existingText ? existingText : `${existingText}\n\n${incoming}`
  return refs.length > 0 ? { text: merged, references: refs } : merged
}

function formatBeatLine(shotNum: number, startMs: number, desc: string): string {
  const total = Math.max(0, Math.round(startMs))
  const ts = `${String(Math.floor(total / 60_000)).padStart(2, "0")}:${String(Math.floor((total % 60_000) / 1_000)).padStart(2, "0")}.${String(total % 1_000).padStart(3, "0")}`
  const match = /^(\[shot[ \t]+\d+\])([\s\S]*)$/i.exec(desc)
  if (!match) return `[Shot ${shotNum}] At ${ts}, ${desc}`
  const rest = match[2].trimStart()
  if (/^at /i.test(rest)) return desc
  return rest ? `${match[1]} At ${ts}, ${rest}` : `${match[1]} At ${ts}`
}

function startsWithH3Header(text: string): boolean {
  const first = text.split("\n").find((line) => line.trim() !== "")?.trim()
  if (!first) return false
  const close = first.startsWith("[") ? first.indexOf("]") : -1
  const token = close > 0 ? first.slice(1, close) : first.includes(":") ? first.slice(0, first.indexOf(":")) : ""
  return token !== "" && H3_HEADERS.has(token.trim().toLowerCase().replace(/[\s-]+/g, "_"))
}

function composeLegacyH3(fields: Fields, foldKeys: readonly string[], includeInstructions: boolean): { text: string; refs: unknown[]; durationS?: number } {
  const refs: unknown[] = []
  const part = (key: string): string => {
    if (!foldKeys.includes(key) && !(key === "instructions" && includeInstructions)) return ""
    const value = fields[key]
    if (value == null) return ""
    appendUniqueRefs(refs, promptRefsOf(value))
    return promptTextOf(value)
  }
  const [summaryTxt, instrTxt, soundscapeTxt, musicTxt] = [part("summary"), part("instructions"), part("soundscape"), part("music")]
  const beatLines: string[] = []
  let [totalDurS, cumulativeMs, hasBeats] = [0, 0, false]
  if (foldKeys.includes("beats")) {
    const beats = rowsIn(fields.beats)
    if (beats.length > 0) {
      hasBeats = true
      for (const beat of beats) {
        const durS = typeof beat.duration === "number" && Number.isFinite(beat.duration) && beat.duration >= 0 ? beat.duration : 15
        if (beat.description != null) {
          appendUniqueRefs(refs, promptRefsOf(beat.description))
          const desc = promptTextOf(beat.description)
          if (desc) beatLines.push(formatBeatLine(beatLines.length + 1, cumulativeMs, desc))
        }
        cumulativeMs += durS * 1_000
        totalDurS += durS
      }
    }
  }
  const lead = summaryTxt && instrTxt && summaryTxt !== instrTxt ? `${summaryTxt}\n\n${instrTxt}` : summaryTxt || instrTxt
  const hasOther = beatLines.length > 0 || Boolean(soundscapeTxt) || Boolean(musicTxt)
  const sections: string[] = []
  if (lead) sections.push(!hasOther || startsWithH3Header(lead) ? lead : `summary:\n${lead}`)
  if (beatLines.length > 0) sections.push(`detailed_description:\n${beatLines.join("\n")}`)
  if (soundscapeTxt) sections.push(`overall_soundscape:\n${soundscapeTxt}`)
  if (musicTxt) sections.push(`non_diegetic_music:\n${musicTxt}`)
  return { text: sections.join("\n\n"), refs, durationS: hasBeats ? Math.min(15, Math.max(5, Math.round(totalDurS))) : undefined }
}

/**
 * Moves/folds a box's primary text and any unmigrated legacy prompt fields (`instructions`,
 * MiniMax-H3 `summary`/`beats`/`soundscape`/`music`) into `toField` without dropping existing
 * content. Clears folded source keys to `null` while leaving fields declared by `targetAsks` intact.
 */
function promptTransfer(fields: Fields, from: Tool | undefined, toField: string, targetAsks?: ReadonlySet<string>, overrideFromPrimary?: string): Fields {
  const fromPrimary = overrideFromPrimary ?? mainText(from ? from.fields : fromFields(fields))?.field
  const foldH3 = LEGACY_H3_FIELDS.filter((key) => key !== toField && !targetAsks?.has(key) && key in fields && fields[key] != null)
  const foldInstructions = toField !== "instructions" && !targetAsks?.has("instructions") && "instructions" in fields && fields.instructions != null
  const out: Fields = {}
  let current: unknown = hasPromptContent(fields[toField]) ? fields[toField] : undefined
  let changed = false

  const mergeIn = (text: string, refs: readonly unknown[]) => {
    if (!text && refs.length === 0) return
    const next = current !== undefined ? mergePromptValues(current, text, refs) : refs.length > 0 ? { text, references: [...refs] } : text
    if (current === undefined || canonicalKey(next) !== canonicalKey(current)) { current = next; changed = true }
  }

  if (fromPrimary && fromPrimary !== toField && fromPrimary !== "instructions" && !LEGACY_H3_SET.has(fromPrimary) && fields[fromPrimary] != null && !targetAsks?.has(fromPrimary)) {
    if (hasPromptContent(fields[fromPrimary])) mergeIn(promptTextOf(fields[fromPrimary]), promptRefsOf(fields[fromPrimary]))
    out[fromPrimary] = null
  }
  if (foldH3.length > 0) {
    const composed = composeLegacyH3(fields, foldH3, foldInstructions)
    mergeIn(composed.text, composed.refs)
    for (const key of foldH3) out[key] = null
    if (foldInstructions) out.instructions = null
    if (composed.durationS !== undefined) {
      if (targetAsks?.has("duration_s") && fields.duration_s == null) out.duration_s = composed.durationS
      else if (targetAsks?.has("duration") && fields.duration == null) out.duration = composed.durationS
    }
  } else if (foldInstructions) {
    if (hasPromptContent(fields.instructions)) mergeIn(promptTextOf(fields.instructions), promptRefsOf(fields.instructions))
    out.instructions = null
  }
  if (changed && current !== undefined) out[toField] = current
  return out
}

/** Its words moved from where a box of `from` holds them to where `tool` reads them: the fields that change. */
function wordsTo(fields: Fields, from: Tool | undefined, tool: Tool, overrideFromPrimary?: string): Fields {
  const reads = mainText(tool.fields)?.field ?? "prompt"
  const visibleAsks = new Set(tool.fields.filter((field) => !field.hidden).map((field) => field.field))
  return promptTransfer(fields, from, reads, visibleAsks, overrideFromPrimary)
}

/**
 * Migrates the Original prompt across primary prompt field names and folds any unmigrated legacy
 * prompt fields (`instructions`, MiniMax-H3 `summary`/`beats`/`soundscape`/`music`) into the target
 * primary prompt field without silently dropping existing text. Clears folded source keys to `null`
 * so they never linger as read-only `HeldLine`s, and never touches `enhanced`.
 */
export function migratePromptField(fields: Fields, from: Tool | undefined, to: Tool | undefined): Fields {
  return to ? wordsTo(fields, from, to) : {}
}

/** Whether a box that gets `tool` has a timeline it makes no shots of. That goes with the change: Calcifer would render it with H3 all the same. */
export const leavesTimeline = (fields: Fields, tool: string): boolean => fields[FIELD] != null && !isAutoTool(tool) && !timelineTool(tool)

/**
 * Maps every non-null key in `fields` that is declared `hidden` on either `from` or `to`
 * (excluding platform `OWN` keys and `"prompt"`) to `null`, so switching tools never carries
 * stale hidden (e.g. inferable) overrides across models (`cl-1844`). A timeline goes, too (`leavesTimeline`).
 */
export function hiddenFieldsClearedOnSwitch(
  fields: Fields,
  from: Tool | undefined,
  to: Tool | undefined,
): Record<string, null> {
  const hidden = new Set<string>()
  for (const field of from?.fields ?? []) {
    if (field.hidden) hidden.add(field.field)
  }
  for (const field of to?.fields ?? []) {
    if (field.hidden) hidden.add(field.field)
  }
  const cleared: Record<string, null> = {}
  for (const [field, value] of Object.entries(fields)) {
    if (value != null && hidden.has(field) && !OWN.includes(field) && field !== "prompt") {
      cleared[field] = null
    }
  }
  if (to && leavesTimeline(fields, to.id)) cleared[FIELD] = null
  return cleared
}
/** Whether the words of `field` may mention a clip. */
const takesClips = (field: ToolField) => field.type === "prompt" && (!field.takes || field.takes.includes("video"))

/** What changes a clip in the package of `tool`, which itself makes a new video from what its words mention: MiniMax H3 Edit for MiniMax H3. */
export function clipEditor(tools: Iterable<Tool>, tool: Tool | undefined): Tool | undefined {
  if (!tool || tool.makes !== "video" || !tool.fields.some(takesClips) || tool.fields.some((field) => field.type === "slot" && field.required && field.accept === "video")) return undefined
  return [...tools].find((other) => other.id !== tool.id && other.package === tool.package && other.makes === "video" && !other.hidden_in_palette && other.fields.some(isEditPlate))
}

/** What a change of the tool asks of the clips in a box's words. */
export interface Clips {
  isVideo: (mention: string) => boolean
  /** What changes clips beside the new tool, which doesn't (`clipEditor`). */
  editor?: Tool
}

/** The clips that `words` mention, each as it's written, in role `role`. One frame of a clip is a picture. */
export const clipsIn = (words: unknown, role: "edit" | "reference", isVideo: Clips["isVideo"]): string[] =>
  [...new Set(textsIn(words).flatMap(mentionsIn))].filter((mention) => mentionRoleOf(mention).kind === role && !framePointOf(mention) && isVideo(mention))

/** `words` with each clip that's marked to be changed as a plain mention. */
function unmarked(words: unknown, isVideo: Clips["isVideo"]): unknown {
  const marked = clipsIn(words, "edit", isVideo)
  return marked.length ? mentionsSaid(words, (mention) => (marked.includes(mention) ? stripRolePrefix(mention) : mention)) : words
}

/** The words where `to` reads them, and the clip in them as what it is to `to`: the fields that change. The one clip they mention is the one to change,
 *  trim and all (`<Edit:Clip>`), where `to` changes clips; beside one that does, `to` only makes new videos, and a clip marked so would come back as it is:
 *  a plain mention. Of several clips none is guessed. */
export function wordsMoved(fields: Fields, from: Tool | undefined, to: Tool, { isVideo, editor }: Clips): Fields {
  const moved = wordsTo(fields, from, to)
  const reads = mainText(to.fields)
  if (!reads || to.makes !== "video") return moved
  const words = reads.field in moved ? moved[reads.field] : fields[reads.field]
  const plate = to.fields.find(isEditPlate)
  if (plate) {
    const plain = clipsIn(words, "reference", isVideo)
    if (fields[plate.field] != null || clipsIn(words, "edit", isVideo).length || new Set(plain.map(baseOf)).size !== 1) return moved
    return { ...moved, [reads.field]: mentionsSaid(words, (mention) => (mention === plain[0] ? `Edit:${mention}` : mention)) }
  }
  const was = from?.fields.find(isEditPlate)?.field
  const held = was === undefined || !takesClips(reads) ? undefined : textsIn(fields[was]).flatMap(mentionsIn)[0]
  let said = editor ? unmarked(words, isVideo) : words
  if (held && !textsIn(said).flatMap(mentionsIn).some((mention) => baseOf(mention) === baseOf(held))) said = withLead(`<${held}>`, said)
  return { ...moved, ...(said !== words ? { [reads.field]: said } : {}), ...(was !== undefined && fields[was] != null ? { [was]: null } : {}) }
}

/** `lead` before a prompt's words, whichever way it holds them. */
function withLead(lead: string, words: unknown): unknown {
  const text = promptTextOf(words)
  const said = text ? `${lead} ${text}` : lead
  return promptRefsOf(words).length ? { ...asObj(words), text: said } : said
}

const nounOf = (kind: string) => (kind === "video" ? "take" : "version")

/** Whether the container already holds a file or a version. A box of words is its words, whatever versions a tool wrote on it (xs-204). */
export const holdsPictures = (asset: Asset) => asset.kind !== "text" && Boolean(asset.prefixes?.some((version) => !version.failure) || asset.sha256)

function rowBack(asset: Asset): Partial<Asset> {
  const { tool, kind, noun, standing, fields, prefixes, versions, version, approved, status, timeline } = asset
  return { tool, kind, noun, standing, fields, prefixes, versions, version, approved, status, timeline }
}

/** What `lora` and `models` keep on `next`, and what they lose: a LoRA is for a family, and a slot of `models` for a tool. */
export function addOnsOn(fields: Fields, from: Tool | undefined, next: Tool): { kept: Fields; lost: string[] } {
  const runs = modelsOf(next)
  const same = modelsOf(from).some((held) => held.family && runs.some((model) => model.family === held.family))
  let [lora, models] = [fields.lora, fields.models]
  const lost: string[] = []
  for (const addOn of addOnsOf(lora, models)) {
    if (same && (!addOn.slot || runs.some((model) => model.slot === addOn.slot))) continue
    lost.push(`${addOn.lora ? "the LoRA" : "the fine-tune"} ${wordOf(addOn.ref)}`)
    const off = takenOff(addOn, lora, models)
    if ("lora" in off) lora = off.lora
    if ("models" in off) models = off.models
  }
  return { kept: { lora: lora ?? null, models: models ?? null }, lost }
}

/** Where a box of `tool` reads a box of `kind`, as Calcifer's `reads_kind`: its first required slot of that kind, else its first prompt. `able`:
 *  only a prompt that takes that kind, and any prompt takes words. */
export function readsFrom(tool: Tool, kind: string, able = false): ToolField | undefined {
  const slot = tool.fields.find((field) => field.required && field.type === "slot" && field.accept === kind)
  return slot ?? tool.fields.find((field) => field.type === "prompt" && (!able || kind === "text" || !field.takes || field.takes.includes(kind)))
}

/** Where a tool going on a picture or a video reads it, as Calcifer writes it (`with_tool`): its first required slot of that kind, else the start of its first
 *  prompt. `able`: a new box made from it, which reads it only where it can (`readsBox`). */
export function startsFrom(tool: Tool, kind: string, fields: Fields, own: string, able = false): Fields {
  const field = readsFrom(tool, kind, able)
  if (field?.type === "slot") return fields[field.field] === undefined ? { [field.field]: own } : {}
  if (!field) return {}
  const existing = fields[field.field]
  const words = typeof existing === "string" ? existing : promptTextOf(existing)
  const refs = promptRefsOf(existing)
  const named = (mention: string) => baseOf(mention).toLowerCase()
  // Whole or trimmed, to change or only mentioned; one frame of it, or it in a slot, is something else.
  if (mentionsIn(words).some((mention) => named(mention) === named(own.slice(1, -1)) && mentionRoleOf(mention).kind !== "slot" && !framePointOf(mention) && !angleOf(mention))) return {}
  const nextText = words ? `${own} ${words}` : own
  return { [field.field]: refs.length > 0 ? { text: nextText, references: refs } : nextText }
}

/** Whether `tool`, let go on a box of another kind, makes a new box of its own kind beside it that reads it (Calcifer's `reads`, xs-204): an LLM on a
 *  picture, an image-to-video tool on an image. Words another tool wrote aren't words a mention reads yet. */
export const readsBox = (tool: Tool, asset: Asset): boolean =>
  tool.id !== TEXT_TOOL.id && !madeHere(tool.id) && tool.makes !== asset.kind && !(asset.kind === "text" && asset.tool) && Boolean(readsFrom(tool, asset.kind, true))

/** `tool` going on `asset`, whatever it holds now. `fields` is what it says, what's typed included, and `looked` the version being looked at. */
export function goingOn(asset: Asset, fields: Fields, from: Tool | undefined, tool: Tool, looked?: number, clips: Clips = { isVideo: () => false }): ToolStep {
  const initial = Object.fromEntries(Object.entries(startingFields(tool)).filter(([field]) => fields[field] == null))
  const back = { row: rowBack(asset), tool: asset.tool ?? "", fields: { ...Object.fromEntries(Object.keys(initial).map((field) => [field, fields[field] ?? null])), node_kind: fields.node_kind ?? null } as Fields }
  const row: Partial<Asset> = { tool: tool.id, kind: holdsPictures(asset) ? asset.kind : tool.makes, noun: holdsPictures(asset) ? asset.noun : nounOf(tool.makes), timeline: tool.id === "cozy/edit" ? { fps: 24, tracks: [{ clips: [] }] } : undefined }
  const leaves: Fields = leavesTimeline(fields, tool.id) ? { [FIELD]: null } : {}
  const gone = FIELD in leaves ? ["its timeline"] : []
  if (FIELD in leaves) back.fields = { ...back.fields, [FIELD]: fields[FIELD] }
  if (!asset.tool && !holdsPictures(asset)) {
    // Its words are the prompt.
    const words = wordsMoved(fields, undefined, tool, clips)
    const sentFields = { ...initial, ...words, ...leaves, node_kind: tool.makes }
    back.fields = { ...back.fields, ...Object.fromEntries(Object.keys(words).map((field) => [field, fields[field] ?? null])) }
    const shown = Object.fromEntries(Object.entries({ ...fields, ...sentFields }).filter(([, value]) => value !== null))
    return { row: { ...row, standing: "missing", fields: shown }, tool: tool.id, fields: sentFields, back, lost: gone }
  }
  // On pictures: its prompt starts from the version shown, and what's approved stays as it was (Paul, 11-06). A lone file is its version 1.
  if (!asset.tool) {
    const succeeded = (asset.prefixes ?? []).filter((version) => !version.failure)
    const first = succeeded.length ? undefined : 1
    const number = first ?? looked ?? asset.version ?? succeeded.at(-1)?.number
    const main = first && asset.sha256 && asset.path && asset.field ? { output: asset.field, path: asset.path, sha256: asset.sha256, field: asset.field, width: asset.width, height: asset.height, duration_ms: asset.duration_ms, alpha: asset.alpha } : undefined
    const numbered: Partial<Asset> = main ? { prefixes: [{ number: 1, prefix: main.sha256.slice(0, 12), main }], versions: 1, version: 1, ...(asset.pinned ? { approved: 1 } : {}) } : {}
    const target = readsFrom(tool, asset.kind)
    const hasEdit = textsIn(fields).flatMap(mentionsIn).some(isEditMention)
    // Marked to change, a clip comes back as it is from a tool that only makes new ones. Calcifer would mark it, so the words are sent.
    const plain = clips.editor !== undefined && asset.kind === "video"
    const own = target?.type === "slot" || hasEdit || plain ? `<self.${number}>` : `<edit:self.${number}>`
    const migrated = wordsTo(fields, undefined, tool, "prompt")
    const hasMigrated = Object.keys(migrated).length > 0
    const held = hasMigrated ? { ...fields, ...migrated } : fields
    let words = startsFrom(tool, asset.kind, held, own)
    if (plain && target?.type === "prompt") words = { [target.field]: unmarked(words[target.field] ?? held[target.field], clips.isVideo) }
    const sentFields: Fields = hasMigrated
      ? { ...initial, ...migrated, ...words, ...leaves, node_kind: tool.makes }
      : { ...initial, ...(plain ? words : {}), ...leaves, node_kind: tool.makes }
    const shown = Object.fromEntries(
      Object.entries({ ...fields, ...initial, ...migrated, ...words, ...leaves, node_kind: tool.makes }).filter(([, value]) => value !== null),
    )
    back.fields = {
      ...back.fields,
      ...Object.fromEntries(Object.keys({ ...migrated, ...words }).map((field) => [field, fields[field] ?? null])),
    }
    return { row: { ...row, ...numbered, fields: shown }, tool: tool.id, fields: sentFields, back, lost: gone }
  }
  // A swap: what the new tool visibly asks of keeps, and so do its words (including any unmigrated legacy fields),
  // in the field it reads them from. Never copy hidden (e.g. inferable) fields across tool switches (cl-1844).
  const asks = new Set(tool.fields.filter((field) => !field.hidden).map((field) => field.field))
  const { kept: addOns, lost } = addOnsOn(fields, from, tool)
  lost.push(...gone)
  const send: Fields = { ...initial, ...hiddenFieldsClearedOnSwitch(fields, from, tool), node_kind: tool.makes }
  for (const field of Object.keys(fields)) {
    if (!asks.has(field) && !OWN.includes(field) && field !== "prompt") send[field] = null
  }
  Object.assign(send, wordsMoved(fields, from, tool, clips))
  if (JSON.stringify(addOns.lora ?? undefined) !== JSON.stringify(fields.lora)) send.lora = addOns.lora
  if (JSON.stringify(addOns.models ?? undefined) !== JSON.stringify(fields.models)) send.models = addOns.models
  const shown = Object.fromEntries(Object.entries({ ...fields, ...send }).filter(([, value]) => value !== null))
  back.fields = Object.fromEntries(Object.keys(send).map((field) => [field, fields[field] ?? null]))
  return { row: { ...row, fields: shown }, tool: tool.id, fields: send, back, lost }
}

/** Its tool coming off leaves the box's kind and its words: where `from`, that tool, held them (folding any legacy fields into `prompt`), or on a box of words as its text. */
export function comingOff(asset: Asset, fields: Fields, from: Tool | undefined): ToolStep {
  const primary = mainText(from ? from.fields : fromFields(fields))?.field
  const target =
    asset.kind === "text"
      ? "text"
      : !primary || primary === "instructions" || LEGACY_H3_SET.has(primary)
        ? "prompt"
        : primary
  const transferred = promptTransfer(fields, from, target)
  const finalWords = target in transferred ? transferred[target] : fields[target]
  const hasWords = hasPromptContent(finalWords)
  // Named in what's sent, they stay as the rest of what the tool asked goes (folding legacy fields into `prompt`/`text`).
  const kept: Fields =
    asset.kind !== "text"
      ? { ...transferred, ...(hasWords ? { [target]: finalWords } : {}) }
      : { ...transferred, ...(hasWords && !(target in transferred) ? { text: finalWords } : {}) }
  const shownKept: Fields = hasWords && asset.kind !== "text" ? { [target]: finalWords } : {}
  const own = {
    ...Object.fromEntries(Object.entries(fields).filter(([field]) => OWN.includes(field))),
    ...shownKept,
    node_kind: asset.kind,
  }
  const gone = Object.keys(fields).filter((field) => !OWN.includes(field))
  const back: ToolStep["back"] = {
    row: rowBack(asset),
    tool: asset.tool ?? "",
    fields: {
      ...Object.fromEntries(Object.keys(kept).map((field) => [field, fields[field] ?? null])),
      ...Object.fromEntries(gone.map((field) => [field, fields[field]])),
      node_kind: fields.node_kind ?? null,
    },
  }
  if (holdsPictures(asset)) return { row: { tool: undefined, standing: "current", fields: own, timeline: undefined }, tool: "", fields: { ...kept, node_kind: asset.kind }, back, lost: [] }
  if (asset.kind !== "text") return { row: { tool: undefined, kind: asset.kind, noun: asset.noun, standing: "missing", fields: own, timeline: undefined }, tool: "", fields: { ...kept, node_kind: asset.kind }, back, lost: [] }
  return {
    row: { tool: undefined, kind: "text", noun: "version", standing: "current", fields: { ...own, text: hasWords ? finalWords : "" } },
    tool: "",
    fields: kept,
    back: { ...back, fields: { ...back.fields, text: fields.text ?? null } },
    lost: [],
  }
}

/** What a tool can't use, in words. */
const KIND_WORDS: Record<string, string> = { image: "images", video: "videos", audio: "audio", text: "text" }

/** Why `tool` can't go on `asset`, or null when it can: a tool goes on any box of the kind it makes (tools §9). One that can't read the picture
 *  goes on all the same, and what it can't use is struck through, saying why (Paul, 11-16: "you can attach an image tool to any image"). On a box
 *  of another kind it reads, it makes a new box from it (`readsBox`); only where it can't read it at all does nothing change. */
export function wontGoOn(tool: Tool, asset: Asset, name: string): string | null {
  if (tool.id === CHARACTER_TOOL.id) return "Place a Character on open canvas"
  if (asset.fields?.character) return "Open the Character to add references or create a Look"
  if (tool.id === TEXT_TOOL.id) return "Text is a box of its own: let it go on open canvas"
  if (toolFitsNode(tool, asset) || readsBox(tool, asset)) return null
  if (tool.makes === asset.kind) return `${toolName(tool)} can't go on ${name}`
  if (madeHere(tool.id)) return `${toolName(tool)} makes ${KIND_WORDS[tool.makes] ?? tool.makes}. Drop it on ${indefiniteArticle(tool.makes)} ${tool.makes} box or on open canvas`
  if (asset.kind === "text" && asset.tool && readsFrom(tool, "text", true)) return `${toolName(tool)} can't read what ${name}'s tool writes yet`
  return `${toolName(tool)} can't use ${KIND_WORDS[asset.kind] ?? asset.kind}, so it can't go on ${name}`
}

/** A tool carried: dropped on a box it goes on, or takes the place of the one there, and the box opens (`putTool`); on a box of another kind it reads,
 *  a new box beside it reads it. On open canvas it's a new box. Anywhere else nothing changes, and a note says why. */
export const carryingTool = (tool: Tool): Carried => ({
  canvas: true,
  whyNot(name, view) {
    if (!view?.asset) return `${toolName(tool)} can't go on ${name}`
    return wontGoOn(tool, view.asset, name)
  },
  put: (store, name) => store.putTool(name, tool),
})

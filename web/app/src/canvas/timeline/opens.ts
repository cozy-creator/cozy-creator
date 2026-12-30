// Which video boxes open with the timeline: only one that has a timeline. Every other opens on its words and takes, a new one too (cl-1913).
import type { Asset } from "../../api/calcifer"
import { canonicalToolId } from "../autoRoute"
import { onlyHere } from "../pageFiles"
import { orbitOf, selectedOf, shownOf, valueIn, valuesOf, viewedFailedVersion } from "../shown"
import type { NodeRecord } from "../state"
import { addShotAndClip, initialPlanV2, MAX_SHOT_FRAMES, maxKeyframeSeconds, rateOf, type ShotKeyframe, type VideoPlanV2 } from "./videoPlan"

export const FIELD = "video_timeline"
/** The model, and its function where a box names that: from a file or `cozy apply`. */
const TOOLS = ["minimax-h3", "minimax-h3/generate"]

/** Whether `tool` makes shots of a timeline out of words. */
export const timelineTool = (tool: string | null | undefined): boolean => typeof tool === "string" && TOOLS.includes(canonicalToolId(tool))
export const makesShots = (asset: Asset | null | undefined): boolean => asset?.kind === "video" && !asset.timeline && timelineTool(asset.tool)

/** What the timeline's page shows of the box itself, and what kind of box it is: set, nothing is lost there. */
const SHOWN = new Set(["quality", "turbo", "node_kind", "starred"])
const blank = (value: unknown) => value == null || (typeof value === "string" ? !value.trim() : Array.isArray(value) && !value.length)

/** An H3 box nobody has written, set, given or rendered anything in. */
export function isNewVideo(view: NodeRecord): boolean {
  const { asset } = view
  if (!makesShots(asset) || asset?.prefixes?.length || asset?.sha256 || asset?.making?.length) return false
  return Object.entries(valuesOf(view)).every(([field, value]) => SHOWN.has(field) || blank(value))
}

export const hasTimeline = (view: NodeRecord | undefined): boolean => view?.asset?.kind === "video" && !view.asset.timeline && valueIn(view, FIELD) != null

/** An empty box somebody has written to Qwen4 in: as it's opened it shows that chat, or nobody would see what Qwen4 asks. */
export const opensOnChat = (view: NodeRecord): boolean => Boolean(view.asset?.director) && !hasTimeline(view) && isNewVideo(view)

/** `ui.newTimeline`: it shows, empty, until Focus leaves: asked for in an empty box, or its last shot was taken out, or it opened on its chat. false:
 * its person goes back to the words. */
export const onTimeline = (view: NodeRecord | undefined): boolean => hasTimeline(view) || Boolean(view?.ui.newTimeline && makesShots(view.asset))

/** Whether Focus shows `view`'s timeline or its chat, and not a failed take or an orbit of it. */
export function isVideoTimelineNode(view: NodeRecord | undefined): boolean {
  if (!view || !onTimeline(view) || viewedFailedVersion(view)) return false
  const file = shownOf(view)
  return !(file && (orbitOf(file) || onlyHere(file.sha256)))
}

/** What a box keeps for itself no longer once its first shot has it: each later shot would get it as well. */
const MOVED = ["first_frame", "last_frame", "keyframes", "seed"]

/** An H3 box's fields once its own words are its timeline's first shot, of its length and seed, and with its pictures. What else the box says
 * (Quality, Turbo, sound) goes for all its shots. One of more than 15 seconds has only its words: it's rendered as its box, which keeps the rest.
 * `chosen`: what Qwen4 read out of the words and the box shows. Nobody reads a shot's words for that, so the shot says it itself. */
export function timelineFromWords(view: NodeRecord, chosen: Readonly<Record<string, unknown>> = {}): { [FIELD]: VideoPlanV2; [moved: string]: unknown } {
  const plan = planFromWords(view, chosen)
  if (plan.frames > MAX_SHOT_FRAMES) return { [FIELD]: { ...plan, shots: plan.shots.map(({ seed: _seed, keyframes: _keyframes, generate_audio: _sound, hear_source_audio: _hears, ...shot }) => shot) } }
  return { [FIELD]: plan, ...Object.fromEntries(MOVED.filter((field) => valueIn(view, field) != null).map((field) => [field, null])) }
}

function planFromWords(view: NodeRecord, chosen: Readonly<Record<string, unknown>>): VideoPlanV2 {
  const plan = initialPlanV2(undefined, 0)
  const fps = rateOf(plan)
  const seconds = Number(valueIn(view, "duration_s") ?? valueIn(view, "duration") ?? chosen.duration_s) || 5
  const frames = Math.max(1, Math.round(seconds * fps))
  const picture = (field: string, at_s: number): ShotKeyframe[] => {
    const image = valueIn(view, field)
    return typeof image === "string" && image.trim() ? [{ image: image.trim(), at_s }] : []
  }
  const pinned = valueIn(view, "keyframes")
  const keyframes = [...picture("first_frame", 0), ...(Array.isArray(pinned) ? (pinned as ShotKeyframe[]) : []), ...picture("last_frame", maxKeyframeSeconds(frames, fps))].sort((a, b) => a.at_s - b.at_s)
  const seed = Number(valueIn(view, "seed") ?? NaN)
  // That it hears no sound isn't said: that would hold for a song that's laid under it later, too.
  const sound = {
    ...(valueIn(view, "generate_audio") == null && typeof chosen.generate_audio === "boolean" ? { generate_audio: chosen.generate_audio } : {}),
    ...(valueIn(view, "hear_source_audio") == null && chosen.hear_source_audio === true ? { hear_source_audio: true } : {}),
  }
  const { plan: made, shotId } = addShotAndClip(plan, { at: 0, prompt: String(valueIn(view, "prompt") ?? ""), keyframes })
  return {
    ...made,
    frames,
    shots: made.shots.map((shot) => (shot.id === shotId ? { ...shot, frames, ...(Number.isInteger(seed) ? { seed } : {}), ...sound } : shot)),
    clips: made.clips.map((clip) => ({ ...clip, out: frames })),
  }
}

/** The file that a box let go on a timeline puts into its plan: the take itself, as its mention reads it. A picked upscale is only what it plays. */
export const droppedFile = (dropped: NodeRecord) => selectedOf(dropped)

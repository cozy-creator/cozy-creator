// What a video box is in Focus: a video to write, one to change, or one being made. Pure, so it's tested without a page.
import type { Tool, ToolField } from "../../api/calcifer"
import { fieldsOf, mainText } from "../controls"
import { onlyHere } from "../pageFiles"
import { changes } from "../palette"
import { FPS } from "../ranges"
import { orbitOf, shownOf, valueIn, viewedFailedVersion, watched } from "../shown"
import type { NodeRecord } from "../state"
import { lookupTool } from "../autoRoute"
import { lasts, oneShot, USUAL_S } from "./shots"
import { digestOf, initialPlan, rateOf, validPlan, type GenerationSpan, type SourceTake, type VideoPlan } from "./videoPlan"

export const FIELD = "video_timeline"

/** What a part of a video that's changed may last, in seconds, as Calcifer takes it (`video_timeline::one`). */
export const CHANGED_S = { least: 5, most: 15 }

/** What its tool asks for that the shots say: its words, and how long one go of it lasts. */
export interface Writes {
  words: ToolField
  length: ToolField
  least: number
  most: number
  usual: number
  /** A render makes a shot of any length. */
  longer: boolean
  /** A render makes several shots, one film with cuts. */
  several: boolean
}

export type ShotsView =
  | { kind: "unreadable" }
  | ({ kind: "write"; plan: VideoPlan } & Writes)
  | { kind: "change"; plan: VideoPlan; take: SourceTake; mark?: GenerationSpan; from?: string; blocked?: string }
  | { kind: "making"; plan: VideoPlan }

/** Said of a tool once Calcifer makes its goes within one run, and once it makes several shots in one (cl-1580). */
type LongerTool = Tool & { any_length?: boolean; several_shots?: boolean }

function writes(view: NodeRecord, tools: Map<string, Tool>): Writes | undefined {
  const tool = lookupTool(tools, view.asset?.tool, "video")
  if (!view.asset || tool?.makes !== "video" || tool.role === "upscale" || changes(tool)) return
  const fields = fieldsOf(view.asset, tools)
  const words = mainText(fields)
  const length = fields.find((field) => field.type === "number" && (field.field === "duration_s" || field.field === "duration"))
  if (!words || !length) return
  return { words, length, least: length.min ?? 1, most: length.max ?? Number.POSITIVE_INFINITY, usual: Number(length.default) || USUAL_S, longer: Boolean((tool as LongerTool).any_length), several: Boolean((tool as LongerTool).several_shots) }
}

/** One shot, made in one go: saved as the box's words and length, as it always was. Only more than that is a timeline. */
export const isOneGo = (plan: VideoPlan, most: number) => plan.generate.length === 1 && plan.frames <= most * rateOf(plan)

const planned = (view: NodeRecord) => {
  const saved = valueIn(view, FIELD)
  return validPlan(saved) ? { ...saved, generate: [...saved.generate].sort((a, b) => a.start - b.start) } : undefined
}

function written(view: NodeRecord, held: Writes): VideoPlan {
  const saved = planned(view)
  if (saved && !saved.source && saved.generate.length) return saved
  const words = valueIn(view, held.words.field)
  return oneShot(typeof words === "string" ? words : "", Number(valueIn(view, held.length.field)) || held.usual)
}

function takeShown(view: NodeRecord): SourceTake | undefined {
  const file = shownOf(view)
  if (!file?.path || file.field !== "video" || file.absent || orbitOf(file) || !file.sha256 || onlyHere(file.sha256)) return
  return { name: view.localName, file, takeId: view.asset?.prefixes?.find((take) => take.number === file.number)?.id, number: file.number }
}

/** All of a video, whole: what's marked on it is in its own frames. */
const whole = (plan: VideoPlan) => Boolean(plan.source && !plan.source.at && !plan.source.in && plan.source.out === plan.frames && plan.generate.length < 2)

/** What a video box shows in Focus, or none: then it's as it was. `made` is the timeline the take looked at was made from. */
export function shotsView(view: NodeRecord, tools: Map<string, Tool>, made?: unknown): ShotsView | undefined {
  const asset = view.asset
  if (!view.ui.here || asset?.kind !== "video" || asset.timeline || view.ui.continuing) return
  const saved = valueIn(view, FIELD)
  if (saved != null && !validPlan(saved)) return { kind: "unreadable" }
  const held = writes(view, tools)
  const box = planned(view)
  const watch = watched(view)
  if (watch && watch.number === undefined) {
    if (box?.source) return { kind: "making", plan: box }
    return held && { kind: "making", plan: written(view, held) }
  }
  if (view.ui.hereWords) return held && { kind: "write", plan: written(view, held), ...held }
  const take = takeShown(view)
  if (viewedFailedVersion(view) || !take) return
  const own = initialPlan(take, 0)
  const from = validPlan(made) && made.source && whole(made) ? made : undefined
  const sameFrom = from && box && box.source?.sha256 === from.source?.sha256 && whole(box) ? box : from
  const onIt = box && box.source?.sha256 === digestOf(take.file) && whole(box) ? box : undefined
  const plan = onIt ?? sameFrom ?? own
  const source = plan === onIt || plan === own ? undefined : asset.prefixes?.find((version) => version.main && digestOf(version.main) === plan.source?.sha256)
  const rate = rateOf(plan)
  return {
    kind: "change",
    plan,
    take,
    mark: plan.generate[0],
    ...(plan !== onIt && plan !== own && { from: source ? `v${source.number}` : "another video" }),
    ...(Math.abs(rate - FPS) > 0.001
      ? { blocked: `Only a video of ${FPS} pictures a second can be changed for now.` }
      : plan.frames < CHANGED_S.least * rate
        ? { blocked: `Only a video of ${CHANGED_S.least} s or more can be changed for now.` }
        : box && !box.source && box.generate.length
          ? { blocked: "This box's next take has shots that aren't rendered yet." }
          : {}),
  }
}

/** Why `plan` can't be rendered yet, if it can't. */
export function unrendered(plan: VideoPlan, { most, longer, several }: Writes): string | undefined {
  if (isOneGo(plan, most)) return
  if (plan.generate.length > 1 && !several) return longer ? "Only one shot can be rendered for now, of any length" : `Only one shot of up to ${most} s can be rendered for now`
  if (!longer) return `Only one shot of up to ${most} s can be rendered for now`
}

/** What's marked where nobody has said: all of it, or as much as goes from `frame` on. */
export function markable(plan: VideoPlan, frame: number): { start: number; end: number } {
  const most = Math.round(CHANGED_S.most * rateOf(plan))
  if (plan.frames <= most) return { start: 0, end: plan.frames }
  const start = Math.max(0, Math.min(frame, plan.frames - most))
  return { start, end: start + most }
}

/** `mark` with one end at `frame`, kept as long as a change may be. */
export function markedTo(plan: VideoPlan, mark: { start: number; end: number }, side: "start" | "end", frame: number): { start: number; end: number } {
  const rate = rateOf(plan)
  const [least, most] = [Math.round(CHANGED_S.least * rate), Math.round(CHANGED_S.most * rate)]
  const clamp = (low: number, high: number) => Math.max(low, Math.min(high, frame))
  return side === "start"
    ? { start: clamp(Math.max(0, mark.end - most), Math.max(0, mark.end - least)), end: mark.end }
    : { start: mark.start, end: clamp(Math.min(plan.frames, mark.start + least), Math.min(plan.frames, mark.start + most)) }
}

/** `plan` with its one mark as `mark` says. */
export function withMark(plan: VideoPlan, mark: Partial<GenerationSpan> & { start: number; end: number }): VideoPlan {
  const was = plan.generate[0] ?? { id: crypto.randomUUID(), cut: true, prompt: "" }
  return { ...plan, generate: [{ ...was, ...mark }] }
}

/** The parts of a film that are there once `frames` of it are: a render's film grows by whole parts. */
export const doneOf = (shots: GenerationSpan[], frames: number) => shots.flatMap((shot) => shot.segments ?? [shot]).filter((part) => lasts(part) > 0 && part.end <= frames + 1).length

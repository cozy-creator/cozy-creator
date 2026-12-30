import { characterOf } from "../character/model"
import type { Machine, Operation, Run, Tool, ToolField } from "../../api/calcifer"
import { COLLAPSED_BODY_HEIGHT, isPlainTextNode } from "../attach"
import {
  glimpseOf,
  isRenderAsked,
  isRenderCanceling,
  type CanvasStore,
  type GlimpseFrame,
  type NodeRecord,
} from "../CanvasStore"
import { compactAutoWords, shapeFallback } from "../cardViewModel"
import { actionsOn } from "../finished"
import type { Box } from "../graph"
import { fieldsOf, isEdit } from "../controls"
import { onlyHere } from "../pageFiles"
import { lookupTool } from "../autoRoute"
import { ratioWords } from "../ratios"
import { shortFailureSummary } from "../FailedTakePanel"
import { faceOf as runFace, faceSettles, short, type Face } from "../RunFace"
import { percentOf } from "../../panels/format"
import type { Installing } from "../../panels/machines/activity"
import { machineInWords } from "../../panels/machines/words"
import { settled } from "../../panels/runs/words"
import { type NodeState, viewState } from "../StateDot"
import { aspectOf, displayAspect, HEAD, makes, orbitOf, ratioOf, sentPictures, shownOf, toolName, valueIn, valuesOf, whyFailed } from "../shown"
import { streamedWords } from "../streamed"
import { clock, lineAt, mentionsIn } from "../text"
import { pickedUpscale, versionIn } from "../versions"

export interface RunContext {
  run?: Run
  machine?: Machine
  on?: Operation
  /** Its package installing before its run is sent, and on which machine (cl-1218). */
  installing?: Operation
  installingOn?: string
  /** Its prompt's rewriter coming to a machine first. */
  rewriter?: Installing
}

/** Logical geometry remains in CanvasStore/controller even when its display objects are culled. */
export interface SceneNode {
  id: string
  name: string
  /** The displayed body's world box, its HEAD included. */
  box: Box
  view: NodeRecord
  selected: boolean
  /** Transient presentation flags; box remains the canonical target used by the store. */
  gliding?: boolean
  dragging?: boolean
  offering?: boolean
  /** Host query subscriptions can supply the same machine/install context as native RunFace. */
  runContext?: RunContext
}

export interface ScenePicture {
  sha256?: string
  path?: string
  kind: string
  alpha?: boolean
  shape?: number
  /** A landed image glimpse is read directly from the run's output endpoint. */
  glimpse?: GlimpseFrame
}

export interface EntitySlot {
  field: string
  target: string
  picture?: ScenePicture
  label: string
}

export interface EntityRow {
  name: string
  description: string
  slots: EntitySlot[]
}

export interface Presentation {
  title: string
  version?: string
  state: NodeState | null
  unseen: number
  kind: string
  picture?: ScenePicture
  references: ScenePicture[]
  words: string
  /** A submitted model prompt has separate structured attachments. */
  literalWords?: boolean
  /** Mentions in `words` its tool can't use there (cl-944). */
  unused: string[]
  /** Mentions drawn struck through: gone, or of a kind its tool can't use (Paul, 11-12). */
  struck: string[]
  note: string
  error?: string
  tool: string
  toolFields?: ToolField[]
  shape: string
  from: string
  /** `settles`: when a phase its face holds back is drawn (RunFace's STEADY_MS). */
  progress?: Face & { time: string; fraction?: number; cancel: boolean; settles?: number }
  duration: string
  /** Its file says it turns, not plays (xs-180): marked at rest, as before the board (cl-1131). */
  orbit: boolean
  /** What it shows is finished, and something can be done with it. */
  more: boolean
  /** Plain un-tooled Text note: receives subtle note styling on canvas. */
  plainNote: boolean
  /** Host node name when attached to another node's right edge. */
  attachedTo?: string
  /** Compact collapsed note strip on the canvas. */
  collapsed: boolean
  entity?: { kind: string; description: string; slots: EntitySlot[]; rows: EntityRow[] }
}

/** Media bounds, under its HEAD. No DOM measurement or duplicate layout owner. */
export function pictureBox(node: SceneNode): Box {
  const { box, view } = node
  if (view.entity) return { ...box }
  if (view.ui.collapsed && view.asset?.kind === "text") return { x: box.x, y: box.y + HEAD, w: box.w, h: COLLAPSED_BODY_HEIGHT }
  return { x: box.x, y: box.y + HEAD, w: box.w, h: Math.max(1, box.w / aspectOf(view)) }
}

function pictureOf(view: NodeRecord): ScenePicture | undefined {
  // Rendering a later Look must never change the Character's cover on the board.
  const character = characterOf(valueIn(view, "character"))
  if (character) {
    const look = character.looks[0]
    const take = look.takes.find((item) => item.id === look.approved)
    return take && { sha256: take.face, kind: "image" }
  }
  const shown = shownOf(view)
  // A file kept on another computer has no thumbnail here: it says where it is instead (as the RC's canvas did; asking 404s).
  if (shown && !shown.absent && ["image", "video", "audio"].includes(shown.field)) {
    return { sha256: shown.sha256, path: shown.path, kind: shown.field, alpha: shown.alpha ?? undefined, shape: shown.display_aspect ?? undefined }
  }
  const glimpse = glimpseOf(view)
  // Once a single-image output lands locally (`item.url` truthy), `arriving` flips false before
  // `project.changed` clears `shown.absent`; show `glimpse` directly to bridge that gap.
  if (glimpse?.media === "image" && view.ui.viewed === undefined && (!shown || (shown.absent && shown.run !== undefined && glimpse.number === shown.run))) {
    return { kind: "image", glimpse }
  }
  const first = view.asset?.timeline?.tracks[0]?.clips.find((clip) => clip.sha256 && !clip.missing)
  if (!shown && first?.sha256) return { sha256: first.sha256, kind: "video" }
  return undefined
}

function shapeOf(view: NodeRecord, tools: Map<string, Tool>): string {
  const asset = view.asset
  if (!asset || view.ui.shape) return view.ui.shape ? ratioWords(view.ui.shape) : ""
  const field = fieldsOf(asset, tools).find((held) => held.type === "shape")
  const value = field ? valueIn(view, field.field) : undefined
  if (typeof value === "string" && ratioOf(value)) return ratioWords(value)
  const shown = shownOf(view, Boolean(asset.fields?.character))
  const asked = asset.prefixes?.find((version) => version.number === shown?.number)?.aspect_ratio
  if (asked && ratioOf(asked)) return ratioWords(asked)
  const measured = displayAspect(shown)
  if (measured) return ratioWords(measured)
  if (!field) return ""
  if (field.auto) return compactAutoWords(view)
  return ratioWords(shapeFallback(field))
}

function slotsOf(store: CanvasStore, links?: Record<string, string>): EntitySlot[] {
  return Object.entries(links ?? {}).map(([field, target]) => {
    const view = store.get(target)
    const shown = view && shownOf(view)
    return {
      field, target,
      picture: view && shown?.field !== "audio" ? pictureOf(view) : undefined,
      label: view?.asset?.standing === "making" ? "making" : field,
    }
  })
}

/** Same domain helpers as Card/Media/RunFace. This projection does not mutate, fetch, subscribe or keep document state. */
export function present(store: CanvasStore, node: SceneNode, now = Date.now()): Presentation {
  const { view, name } = node
  const asset = view.asset
  const tools = store.tools.get()
  const shown = shownOf(view, Boolean(asset?.fields?.character))
  const kind = view.entity?.kind ?? shown?.field ?? asset?.kind ?? "file"
  const values = valuesOf(view)
  const line = asset ? lineAt(values, fieldsOf(asset, tools)) : null
  let words = line?.words ?? "", at = line?.at
  // A box of words a tool wrote shows what it wrote, as a picture shows its picture (xs-204).
  if (shown?.field === "text" && asset?.tool) { words = shown.text ?? ""; at = undefined }
  const tool = asset?.tool ? lookupTool(tools, asset.tool, asset.kind) : undefined
  const run = node.runContext?.run ?? view.run
  const arriving = Boolean(shown?.absent && run?.status === "completed" && run.output.some((item) => !item.stays && !item.checkpoint && !item.url))
  // A file only this page has, and that it can't draw.
  const coming = onlyHere(shown?.sha256) && !store.files.drawn(shown?.sha256)
  const output = coming ? undefined : pictureOf(view)
  const onItsWay = asset?.standing === "making" || Boolean(view.ui.queued) || isRenderAsked(view)
  const references: ScenePicture[] = []
  let literalWords = false
  if (onItsWay && asset && makes(view) && !asset.timeline && ["image", "video"].includes(asset.kind) && asset.rendering == null) {
    const control = fieldsOf(asset, tools).find((field) => field.type === "prompt")
    const input = run?.request?.input
    const said = control && input?.[control.field]
    const asked = said && typeof said === "object" && !Array.isArray(said) ? (said as { text?: unknown }).text : said
    // A known run's own input is authoritative. Until its full read arrives, another edit cannot stand in for what it was sent.
    if (run) { words = typeof asked === "string" ? asked : ""; at = control?.field; literalWords = true }
    const sent = sentPictures(input)
    if (sent) references.push(...sent.map((sha256) => ({ sha256, kind: "image" })))
    else if (!run) references.push(...store.mentionedPictures(name).map((picture) => ({ sha256: picture.sha256, kind: "image", shape: picture.shape })))
  }
  // Its run writing words: they stand in for what it showed, growing as they come, until its version lands with them (xs-209).
  const writing = asset?.tool && (onItsWay || arriving) ? streamedWords(run) : undefined
  if (writing) { words = writing; at = undefined }
  let progress: Presentation["progress"]
  if (asset && (onItsWay || arriving) && asset.rendering == null) {
    const waits = asset.standing === "making" || !onItsWay ? null : store.waitsFor(name)
    const face = runFace({
      view, ...node.runContext, run,
      waits: waits && !node.runContext?.on ? waits : undefined,
      ahead: store.aheadOf(name), preparing: store.preparing(name), canceling: isRenderCanceling(view),
      boxOf: (number) => store.boxOfRun(number),
      project: store.projectId,
    })
    const left = run?.status === "completed" ? run.arriving?.eta_s : run?.progress?.eta_s
    const since = run ? Math.max(0, (now - run.created_at_ms) / 1000) : undefined
    const active = Boolean(run && !["canceling", "canceled", "failed"].includes(face.phase) && (!settled(run) || face.phase === "result"))
    const began = run ? (run.started_at_ms ?? run.accepted_at_ms ?? run.created_at_ms) : undefined
    const elapsed = active && began != null ? Math.max(0, (now - began) / 1000) : undefined
    const time = active && since !== undefined && left != null && left > 0 ? `${short(since)} of ${short(since + left)}` : elapsed !== undefined ? short(elapsed) : ""
    progress = {
      ...face, time, cancel: !["canceling", "canceled", "failed", "result"].includes(face.phase), settles: faceSettles(name, store.projectId) ?? undefined,
      fraction: active && since !== undefined && left != null && left > 0 ? Math.min(0.99, since / (since + left)) : undefined,
    }
  } else if (asset?.rendering != null) {
    progress = { phase: "local", machine: "", state: `Rendering ${percentOf(asset.rendering)}%`, time: "", fraction: asset.rendering, cancel: false }
  } else {
    const why = store.chatOf(name) ? null : whyFailed(view)
    if (why) progress = { phase: "failed", machine: "", state: shortFailureSummary(name, why), time: "", cancel: false }
  }
  const pickup = asset?.prefixes?.find((version) => version.number === shown?.number)?.pickup
  const continued = pickup && store.mentionOf(pickup.take.replace(/^<|>$/g, ""), name)
  const from = continued && continued.name !== name ? `from ${continued.name}` : ""
  let note = ""
  if (shown?.absent && !arriving && !output) note = shown.machine ? `Stored on ${machineInWords(shown.machine)}` : "Stored on another computer"
  else if (coming) note = "Uploading the file"
  else if (!output && asset?.fields?.character) {
    const count = characterOf(valueIn(view, "character"))?.raws.length
    note = count ? `${count} photo${count === 1 ? "" : "s"}` : "Drop photos here"
  } else if (!output && !words) note = isEdit(asset) ? "Drag videos and images here" : kind === "audio" ? "Audio" : kind === "file" ? "A file" : makes(view) ? kind === "video" ? "Video" : kind === "image" ? "Image" : store.chatOf(name) ? "Double-click to chat" : "" : ""
  const unused = (asset?.unused ?? []).filter((one) => one.at === at).map((one) => one.mention)
  const struck = literalWords ? [] : mentionsIn(words).filter((mention) => asset?.missing?.includes(mention) || unused.includes(mention) || store.mentionOf(mention, name)?.gone)
  return {
    struck, literalWords,
    title: view.localName,
    version: [asset?.starred && "★", ...(asset?.kind !== "text" && shown?.number !== undefined ? [`v${shown.number}`, pickedUpscale(versionIn(asset, shown.number))?.size] : [])].filter(Boolean).join(" · ") || undefined,
    state: view.entity ? view.ui.linked === "failed" ? "failed" : view.ui.linked === "making" ? "running" : null : viewState(view),
    unseen: asset?.unseen?.length ?? 0, kind, picture: output, references, words, note,
    unused,
    error: view.ui.refused,
    tool: asset?.tool && !isEdit(asset) ? tool ? toolName(tool) : asset.tool : "",
    toolFields: tool?.fields,
    shape: shapeOf(view, tools), from: isEdit(asset) ? "Timeline" : from, progress,
    duration: shown?.duration_ms ? clock(shown.duration_ms) : "",
    orbit: shown?.field === "video" && !shown.absent && orbitOf(shown) !== null,
    more: !onItsWay && actionsOn(view, tools).length > 0,
    plainNote: isPlainTextNode(asset),
    attachedTo: view.ui.attachedTo,
    collapsed: Boolean(view.ui.collapsed && asset?.kind === "text"),
    entity: view.entity ? {
      kind: view.entity.kind, description: view.entity.description ?? "", slots: slotsOf(store, view.entity.links),
      rows: (view.entity.subs ?? []).map((sub) => ({ name: sub.name, description: sub.description ?? "", slots: slotsOf(store, sub.links) })),
    } : undefined,
  }
}

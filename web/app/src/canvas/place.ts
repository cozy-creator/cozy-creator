import { ApiError, type Client } from "../api/client"
import { lost } from "../api/outbox"
import { projectRetired } from "../api/transport"
import { hashFile, inLine, sendFile } from "../api/upload"
import { say } from "../ui/notes"
import type { Asset, Imported, Card, Tool, Opened } from "../api/calcifer"
import {
  CARD_WIDTH,
  asNodeId,
  placingOf,
  type CanvasStore,
  type CarriedFile,
  type MediaKind,
  type NodeRecord,
  type PendingImage,
  type PlacingStage,
  type Pushes,
} from "./CanvasStore"
import { NOT_YET, QUIET_RENDER } from "./state"
import { clampCardBox, clampWorldPoint } from "./board/Camera"
import { initialCharacter } from "./character/model"
import { CHARACTER_TOOL, startingFields, STORYBOARD_TOOL, TEXT_TOOL } from "./controls"
import { type CopiedBox, copyOf } from "./copy"
import { tile } from "./homes"
import { asName, nameKey, stemName } from "./names"
import { pictureSize } from "./pictureSize"
import { heightFor, underOf, valuesOf } from "./shown"
import { mentionsMoved } from "./text"

const GAP = 32
/** How long a drop waits for its pictures to decode before it's placed anyway, each then drawn as it's ready. */
const DECODE_MS = 1500

function raceAbort<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  const abortReason = () => signal.reason ?? new DOMException("Aborted", "AbortError")
  if (signal.aborted) {
    promise.catch(() => {})
    return Promise.reject(abortReason())
  }
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(abortReason())
    signal.addEventListener("abort", onAbort, { once: true })
    promise.then(
      (value) => {
        signal.removeEventListener("abort", onAbort)
        resolve(value)
      },
      (error) => {
        signal.removeEventListener("abort", onAbort)
        reject(error)
      },
    )
  })
}

function mediaOf(file: File): MediaKind {
  const [type] = file.type.split("/")
  return type === "image" || type === "video" || type === "audio" ? type : "file"
}

type Readied = { url: string; aspect?: number }

/** A dropped picture's own bytes, to show until it's somewhere else: decoded, so its box is drawn with it, and its shape as it's drawn, from its header, else
 *  its decode. What the browser decodes says last, as that's what's shown. */
async function readied(file: File): Promise<Readied> {
  const url = URL.createObjectURL(file)
  const image = new Image()
  image.src = url
  const decoded = image.decode().then(
    () => (image.naturalWidth && image.naturalHeight ? image.naturalWidth / image.naturalHeight : undefined),
    () => undefined,
  )
  const [header, drawn] = await Promise.all([
    pictureSize(file).catch(() => null),
    Promise.race([decoded, new Promise<undefined>((done) => setTimeout(done, DECODE_MS))]),
  ])
  image.removeAttribute("src")
  return { url, aspect: drawn ?? (header ? header.width / header.height : undefined) }
}

export interface Hooks {
  /** Collect local credentials and save recovery before sending an empty canvas's files. */
  create(): Promise<Opened>
  /** The first import on an empty canvas made this project. */
  adopt(id: string, code: string): void
}

/**
 * One act, from the drop to a constant in the project. The element is there at once; the name and the bytes go on side by side, and
 * `POST imports` goes when both are ready. A tab closed before that leaves nothing in the project.
 */
export class Placer {
  private store: CanvasStore
  private client: Client
  private hooks: Hooks
  private made?: Promise<string>
  private nextKey = 0

  constructor(store: CanvasStore, client: Client, hooks: Hooks) {
    this.store = store
    this.client = client
    this.hooks = hooks
  }

  /** One file is named by its field, focused; several take their stems, laid out via the shared `tile` 2D grid from the point
   *  (or centred about `point` when `centred` is true), with no focus. With `then`, none asks: it's told the name each gets. `edit`: what they're part of.
   *  A picture is placed once its shape is read and it's decoded, all of a drop together: each box is there at its own shape, showing its own file, and stays as it is
   *  while the file goes to Calcifer (cl-918). */
  add(files: File[] | PendingImage, point: { x: number; y: number }, then?: (name: string) => void, edit?: string, centred = false) {
    if (!Array.isArray(files)) {
      // Reserve the import in history and the outbox now. Otherwise Undo during
      // PNG encoding targets the previous project edit.
      files.ready.catch(() => {}) // an earlier upload may still own the queue
      return this.lay([files], [], point, then, edit, centred)
    }
    void Promise.all(files.map((file) => (mediaOf(file) === "image" ? readied(file) : undefined))).then((pictures) => this.lay(files, pictures, point, then, edit, centred))
  }

  private lay(files: (File | PendingImage)[], pictures: (Readied | undefined)[], point: { x: number; y: number }, then: ((name: string) => void) | undefined, edit: string | undefined, centred: boolean) {
    if (!this.store.active) {
      for (const picture of pictures) if (picture) URL.revokeObjectURL(picture.url)
      return
    }
    const placing = files.map((file, i) => {
      const media: MediaKind = "ready" in file ? "image" : mediaOf(file)
      const aspect = "ready" in file ? file.aspect : pictures[i]?.aspect
      const stem = stemName(file.name) || "file"
      const placingInfo = { media, stage: "waiting" as const, stem, abort: new AbortController() }
      const tempRecord: NodeRecord = {
        id: asNodeId(`placing-probe:${i}`),
        localName: stem,
        serverName: null,
        overlay: { kind: "creating", tempId: asNodeId(`placing-probe:${i}`), stage: "placing", seq: NOT_YET, placing: placingInfo },
        pose: { kind: "synced", card: { x: 0, y: 0 } },
        render: QUIET_RENDER,
        ui: { aspect },
      }
      // As tall as it is drawn, and the room it keeps under it: no box of the drop lies on another, so none of them moves.
      return { file, media, stem, placingInfo, aspect, tall: heightFor(tempRecord, CARD_WIDTH) + underOf(tempRecord) }
    })
    const block = tile(placing.map(({ tall }) => ({ w: CARD_WIDTH, h: tall })), { gapX: GAP, gapY: GAP })
    const left = centred ? point.x - block.w / 2 : point.x - CARD_WIDTH / 2
    const top = centred ? point.y - block.h / 2 : point.y - 16
    placing.forEach(({ file, stem, placingInfo, aspect, tall }, i) => {
      const key = `placing:${++this.nextKey}`
      const at = clampCardBox({ x: Math.round(left + block.at[i].x), y: Math.round(top + block.at[i].y), w: CARD_WIDTH }, tall)
      // Its step is made when it's sent; what it pushes aside as it's dropped is part of it already.
      const by = edit ?? crypto.randomUUID()
      this.store.addPlacing(key, stem, placingInfo, at, { naming: files.length === 1 && !then, preview: pictures[i]?.url, aspect }, by)
      void this.run(key, file, AbortSignal.any([placingInfo.abort.signal, this.store.signal]), at, then, by, !edit)
    })
  }

  /** A tool dropped at a point: an asset of it, there at once, as wide as what it makes and called what its tool says, `fields` with what it starts with
   *  (a checkpoint dropped is on it). Dropping keeps the current canvas interaction mode. The name it's placed under. */
  addTool(tool: Tool, point: { x: number; y: number }, fields?: Record<string, unknown>): string {
    const bounded = clampCardBox({ x: Math.round(point.x - CARD_WIDTH / 2), y: Math.round(point.y - 16), w: CARD_WIDTH })
    const at = { x: bounded.x, y: bounded.y }
    if (tool.id === CHARACTER_TOOL.id) {
      return this.box("Character", { kind: "image", fields: { node_kind: "image", asset_type: "character", character: initialCharacter() } }, at, "Couldn’t place Character")
    }
    if (tool.id === STORYBOARD_TOOL.id) {
      return this.box("Storyboard", { kind: "image", fields: { node_kind: "image", storyboard: { shots: [] } } }, at, "Couldn’t place Storyboard")
    }
    const text = tool.id === TEXT_TOOL.id
    const timeline = tool.fields.some((field) => field.type === "timeline") ? { fps: 24, tracks: [{ clips: [] }] } : undefined
    const initial = startingFields(tool)
    return this.box(asName(tool.name ?? tool.label), { kind: tool.makes, tool: text ? undefined : tool.id, fields: text ? { text: "", node_kind: "text" } : { ...initial, ...fields, node_kind: tool.makes }, timeline }, at, `Couldn't place ${tool.label}`)
  }

  /** An asset that holds these, there at once, with nothing made yet. */
  private box(wanted: string, { kind, tool, fields, timeline }: Pick<Asset, "kind" | "tool" | "fields" | "timeline">, at: Card, failed: string, edit?: string): string {
    const key = `asset-${crypto.randomUUID()}`
    const text = kind === "text"
    const body = { tool: tool ?? "", name: wanted, fields, kind }
    // Made here, it holds none of what its tool's rules choose yet: they're brought in (cl-1281).
    const row: Asset = { name: "", standing: text ? "current" : "missing", kind, noun: kind === "video" ? "take" : "version", tool, versions: 0, status: "", fields, timeline, chosen: [] }
    return this.store.place(wanted, { asset: row }, at, async (clear, write, pushes) => this.client.newAsset(await this.project(), key, { ...body, at: clear, moves: pushes.moves, placed: pushes.placed }, write), (error) => say(failed, error, { project: this.store.projectId ?? undefined }), undefined, edit)
  }

  /**
   * Boxes copied, laid out as they were and together clear of what's there: their middle at `point`, else beside where they stood. A box of this project
   * is copied with its versions, all of them by one ask; one from elsewhere, or gone since, is made again. All of them are there at once, in the queue like
   * anything else, and a note offers Undo. The names they're placed under.
   */
  paste(boxes: CopiedBox[], point: { x: number; y: number } | null, verb = "Pasted"): string[] {
    const left = Math.min(...boxes.map(({ at }) => at.x))
    const top = Math.min(...boxes.map(({ at }) => at.y))
    const w = Math.max(...boxes.map(({ at }) => at.x + at.w)) - left
    const h = Math.max(...boxes.map(({ at }) => at.y + at.h)) - top
    const middle = clampWorldPoint(point ?? { x: left + w * 1.5 + GAP, y: top + h / 2 })
    const edit = this.store.newStep(`${verb} ${boxes.length === 1 ? "a box" : `${boxes.length} boxes`}`)
    const spot = this.store.clearFor(clampCardBox({ x: Math.round(middle.x - w / 2), y: Math.round(middle.y - h / 2), w, h }, h), edit)
    const at = (box: CopiedBox) => clampCardBox({ x: Math.round(spot.x + box.at.x - left), y: Math.round(spot.y + box.at.y - top), w: Math.round(box.at.w) }, box.at.h)
    const here = boxes.flatMap((box) => ("made" in box && box.from && this.store.get(box.from)?.asset ? [{ from: box.from, at: at(box) }] : []))
    const names = here.length ? this.copies(here, edit) : []
    for (const box of boxes) {
      if ("file" in box) names.push(this.file(box.file, at(box), edit))
      else if (!here.some(({ from }) => from === box.from)) names.push(this.box(box.made.name, box.made, at(box), `Couldn't paste ${box.made.name}`, edit))
    }
    this.pasted(names, edit, verb)
    return names
  }

  /** Each of `names` again beside where they stand, laid out as they are: Ctrl+D, and Duplicate on a box's menu. */
  duplicate(names: string[]): string[] {
    const boxes = names.flatMap((name) => copyOf(this.store, name, true) ?? [])
    return boxes.length ? this.paste(boxes, null, "Duplicated") : []
  }

  /**
   * Boxes of this project copied, each at its row, by one ask: one transaction and one entry of the history, their versions with them and no bytes copied.
   * Each shows its box's at once, a mention of another copied with it naming that one's copy, as Calcifer writes it.
   */
  private copies(boxes: { from: string; at: Card }[], edit: string): string[] {
    const key = `copies-${crypto.randomUUID()}`
    const placing = boxes.map(({ from, at }) => {
      const view = this.store.get(from)!
      const asset: Asset = { ...view.asset!, fields: valuesOf(view) as Asset["fields"], etag: undefined, making: undefined, rendering: undefined }
      return { wanted: asset.name, spec: { asset, aspect: view.ui.aspect, viewed: view.ui.viewed }, dropped: at }
    })
    const said = boxes.length === 1 ? boxes[0].from : `${boxes.length} boxes`
    const names = this.store.placeAll(
      placing,
      async (ats, write, pushes) => {
        const asked = boxes.map(({ from }, i) => ({ from: this.store.servedName(from), at: ats[i] }))
        return this.client.copies(await this.project(), key, { boxes: asked, moves: pushes.moves, placed: pushes.placed }, write)
      },
      (error) => say(`Couldn't copy ${said}`, error, { project: this.store.projectId ?? undefined }),
      undefined,
      edit,
    )
    const moved = new Map(boxes.map(({ from }, i) => [nameKey(from), names[i]]))
    for (const name of names) {
      const asset = this.store.get(name)?.asset
      if (asset) this.store.patchCreatingAsset(name, { ...asset, fields: mentionsMoved(asset.fields, moved) as Asset["fields"] })
    }
    return names
  }

  /** Files from the system's clipboard: each a box near a point, named by what it's called there, and Undo. */
  pasteFiles(files: File[], point: { x: number; y: number }) {
    const names: string[] = []
    const edit = this.store.newStep(`Pasted ${files.length === 1 ? files[0].name : `${files.length} files`}`)
    this.add(
      files,
      point,
      (name) => {
        names.push(name)
        if (names.length === files.length) this.pasted(names, edit)
      },
      edit,
    )
  }

  private pasted(names: string[], edit: string, verb = "Pasted") {
    say(`${verb} ${names.length === 1 ? names[0] : `${names.length} boxes`}`, undefined, { action: { label: "Undo", run: () => this.store.undo({ edit }) }, project: this.store.projectId ?? undefined })
  }

  /** Files dropped on a box with no tool: each its next version, with its slot in the row until it's there. Its bytes upload
   *  outside the outbox (aborted if the project view retires), and the version action is queued once they are held. */
  join(files: File[], name: string) {
    const asset = this.store.get(name)?.asset
    if (!this.store.active || !asset) return
    const kind = asset.kind
    const signal = this.store.signal
    for (const file of files) {
      if (kind && file.type && file.type.split("/")[0] !== kind) {
        say(`${name} is ${an(kind)} ${kind} box, so it can't take ${file.name}`, undefined, { project: this.store.projectId ?? undefined })
        continue
      }
      const held = inLine(async () => {
        signal.throwIfAborted()
        const projectId = await this.project()
        signal.throwIfAborted()
        const digest = await hashFile(file, signal, () => {})
        signal.throwIfAborted()
        if (!this.store.holdsFile(digest.slice("sha256:".length))) await this.reaching(() => sendFile(this.client, file, digest, signal, () => {}, () => {}, projectId), signal)
        return digest
      }, signal)
      this.store.dropVersion(name, file.name, mediaOf(file), held, this.store.joining(name))
    }
  }

  /** A take or version dragged out: its own asset with the same file and what it says it is, there at once, and no new bytes. */
  /** A take carried out of its box onto the canvas moves there (`movedOut`), once its new box is made. */
  addFile(file: CarriedFile, point: { x: number; y: number }) {
    this.file(file, clampCardBox({ x: Math.round(point.x - CARD_WIDTH / 2), y: Math.round(point.y - 16), w: CARD_WIDTH }))
  }

  private file(file: CarriedFile, at: Card, edit?: string): string {
    const key = `import-${crypto.randomUUID()}`
    const { description, from, number } = file
    return this.store.place(
      asName(file.name),
      { landed: { sha256: file.sha256, field: file.field } },
      at,
      async (clear, write, pushes) => this.client.import(await this.project(), key, { source: file.sha256, name: file.name, at: clear, description, moves: pushes.moves, placed: pushes.placed }, write),
      (error) => say(`Couldn't move ${file.name} out onto the canvas`, error, { project: this.store.projectId ?? undefined }),
      (name, _, made) => !file.copy && from !== undefined && number !== undefined && this.store.movedOut(from, number, name, made),
      edit,
    )
  }

  /** `own`: `edit` is this file's alone, its step made once it's named. */
  private async run(key: string, file: File | PendingImage, signal: AbortSignal, dropped: { x: number; y: number; w: number }, then: ((name: string) => void) | undefined, edit: string, own: boolean) {
    const owed = this.store.outbox.owing()
    let queued = false
    try {
      await this.project()
      signal.throwIfAborted()
      const ready = "ready" in file ? file.ready : file
      const bytes = inLine(async () => this.hashAndSend(key, await ready, signal), signal)
      bytes.catch(() => {})
      const named = this.store.whenNamed(key, signal)
      await Promise.race([named, bytes.then(() => named)])
      signal.throwIfAborted()
      // Named, the drop is done: its step and its import take their turn now, before what's done after it, however long its bytes take.
      queued = true
      const asking = this.ask(key, bytes, dropped, edit, own, signal)
      owed()
      try {
        // Awaited apart from `then`: `then?.(await …)` skips the await with no `then`, and its refusal goes nowhere.
        const name = await asking
        then?.(name)
      } catch (error) {
        // What it held went since it looked: moved by another import, or dropped after a day. Send it again.
        if (!(error instanceof ApiError && error.body.code === "file_not_held")) throw error
        const digest = await bytes
        const again = this.store.outbox.owing()
        await inLine(async () => this.send(key, await ready, digest, signal), signal).finally(again)
        const name = await this.ask(key, Promise.resolve(digest), dropped, edit, own, signal)
        then?.(name)
      }
    } catch (error) {
      if (!signal.aborted) say(file.name, error, { project: this.store.projectId ?? undefined })
      // A closed project takes its notes with it. This one is of none, and names nothing in it.
      else if (!this.store.active && "ready" in file) say("The project closed before the view you remembered was saved", undefined, { project: "" })
      if (!signal.aborted || queued) this.store.cancel(key, edit)
      // Its step was made, and nothing of it landed: there's nothing to undo.
      if (queued && own) this.store.history.forget(edit)
    } finally {
      owed()
    }
  }

  /** In the queue at once; sent once `bytes` are held and it's named, as it's called and where it is by then. */
  private async ask(key: string, bytes: Promise<string>, dropped: { x: number; y: number; w: number }, edit: string, own: boolean, placing: AbortSignal): Promise<string> {
    const stem = placingOf(this.store.get(key))?.stem ?? key
    if (own && !this.store.history.stepOf({ edit })) this.store.newStep(`Added ${stem}`, [], edit)
    this.store.joinStep(edit, [key])
    const once = `import-${crypto.randomUUID()}`
    // What its drop pushed aside goes with it, the same on every try: one request, one transaction, one entry.
    let asked: { digest: string; name: string; at: Card; pushes: Pushes } | undefined
    let over = false
    try {
      const send = async (signal: AbortSignal) => {
        if (!asked) {
          let digest: string
          try {
            digest = await raceAbort(bytes, signal)
            await this.store.whenNamed(key, AbortSignal.any([placing, signal]))
            placing.throwIfAborted()
            signal.throwIfAborted()
          } catch (error) {
            // Cancelled before it went: refused, never tried again.
            throw placing.aborted ? new Error("Cancelled") : error
          }
          if (over || !this.store.get(key)) throw new Error("Cancelled")
          this.stage(key, "adding")
          asked = { digest, name: placingOf(this.store.get(key))?.stem ?? key, at: this.store.position(key) ?? dropped, pushes: this.store.pushesFor(edit) }
        }
        const { digest, name, at, pushes } = asked
        return this.client.import(await this.project(), once, { source: digest, name, at, moves: pushes.moves, placed: pushes.placed }, { once: signal, edit })
      }
      const answer = await new Promise<Imported>((done, refused) => this.store.outbox.add({ send, done, refused }))
      this.store.pushesSent(asked!.pushes, answer.kept)
      this.store.land(key, answer, asked!.at, edit)
      return answer.name
    } finally {
      over = true
    }
  }

  /** Where it's got, which nothing shows: only Cancel reads it. */
  private stage(key: string, stage: PlacingStage) {
    if (placingOf(this.store.get(key))?.stage !== stage) this.store.patchPlacing(key, { stage })
  }

  private async hashAndSend(key: string, file: File, signal: AbortSignal): Promise<string> {
    signal.throwIfAborted()
    this.stage(key, "reading")
    const digest = await hashFile(file, signal, () => {})
    // A file the project has needs no bytes: its import moved them out of what's held, so `held` wouldn't know.
    if (!this.store.holdsFile(digest.slice("sha256:".length))) await this.send(key, file, digest, signal)
    return digest
  }

  private async send(key: string, file: File, digest: string, signal: AbortSignal) {
    const projectId = await this.project()
    return this.reaching(() => {
      this.stage(key, "sending")
      return sendFile(this.client, file, digest, signal, () => {}, () => {}, projectId)
    }, signal)
  }

  /** Bytes go again each time they can't reach Calcifer, for as long as it's away: what's dropped meanwhile goes when it's back. */
  private async reaching(work: () => Promise<void>, signal: AbortSignal) {
    for (let tries = 1; ; tries++) {
      signal.throwIfAborted()
      try {
        return await work()
      } catch (error) {
        if (signal.aborted || !lost(error)) throw error
        await this.store.outbox.wait(tries, signal)
      }
    }
  }

  /** One setup for all pending imports. Credentials stay in the local setup form, outside the outbox. */
  private project(): Promise<string> {
    if (!this.store.active) return Promise.reject(projectRetired())
    if (this.store.projectId) return Promise.resolve(this.store.projectId)
    this.made ??= this.hooks.create().then(
      ({ id, code, said }) => {
        if (!this.store.active) throw projectRetired()
        this.store.projectId = id
        for (const line of said ?? []) say(line, undefined, { project: this.store.projectId ?? undefined })
        this.hooks.adopt(id, code ?? "")
        return id
      },
      (error) => {
        this.made = undefined
        throw error
      },
    )
    return this.made
  }
}

/** `a` or `an`, as `kind` is said. */
function an(kind: string): string {
  return /^[aeiou]/i.test(kind) ? "an" : "a"
}

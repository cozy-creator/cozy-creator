import { ApiError, type Client } from "../api/client"
import { lost } from "../api/outbox"
import { projectRetired } from "../api/transport"
import { listed } from "../api/moving"
import { hashFile, inLine, sendFile } from "../api/upload"
import type { Come } from "../app/making"
import { here as told } from "../ui/inPlace"
import type { Asset, Imported, Card, Tool } from "../api/calcifer"
import {
  type Bytes,
  CARD_WIDTH,
  type CanvasStore,
  type CarriedFile,
  type Dropper,
  type MediaKind,
  type NodeRecord,
  type PendingImage,
} from "./CanvasStore"
import { clampCardBox, clampWorldPoint } from "./board/Camera"
import { initialCharacter } from "./character/model"
import { CHARACTER_TOOL, startingFields, TEXT_TOOL } from "./controls"
import { type CopiedBox, copyOf } from "./copy"
import { tile } from "./homes"
import { asName, nameKey, stemName } from "./names"
import { inMemory, letGo, type Read, readDropped } from "./pageFiles"
import { heightFor, hexOf, underOf, valuesOf } from "./shown"
import { QUIET_RENDER } from "./state"
import { indefiniteArticle, mentionsMoved } from "./text"

const GAP = 32
function mediaOf(file: File): MediaKind {
  const [type] = file.type.split("/")
  return type === "image" || type === "video" || type === "audio" ? type : "file"
}

/** The asset a file alone is, as Calcifer says one: its first version, which stands for it. */
function assetOf(kind: MediaKind, sha256: string, { width, height, duration_ms }: Omit<Read, "file">): Asset {
  const main = { output: kind, field: kind, path: "", sha256, width, height, duration_ms }
  const fields = kind === "file" ? undefined : { node_kind: kind }
  return { name: "", standing: "current", kind, noun: kind === "video" ? "take" : "version", versions: 1, last_number: 1, prefixes: [{ number: 1, prefix: "", main }], version: 1, approved: 1, pinned: true, status: "", fields, ...main }
}

export interface Hooks {
  /** Collect local credentials and save recovery before sending an empty canvas's files. */
  create(): Promise<Come>
  /** The first import on an empty canvas made this project. */
  adopt(id: string, code: string): void
}

/**
 * One act, from the drop to a constant in the project. The element is there at once, an asset like any other with its file shown from here
 * (`PageFiles`); its name and its bytes go on side by side, and `POST imports` goes when both are ready. What's done meanwhile goes on past it,
 * but for what changes it, and what a person sends (`Outbox`). A tab closed before that leaves nothing in the project.
 */
export class Placer {
  private store: CanvasStore
  private client: Client
  private hooks: Hooks
  private made?: Promise<string>

  constructor(store: CanvasStore, client: Client, hooks: Hooks) {
    this.store = store
    this.client = client
    this.hooks = hooks
  }

  /** One file is named by its field, focused; several take their stems, laid out via the shared `tile` 2D grid from the point
   *  (or centred about `point` when `centred` is true), with no focus. With a `dropper`, none asks: it's told their names. `edit`: what they're part of.
   *  They're placed once their shapes are read, all of a drop together: each box is there at its own shape, showing its own file, and stays as it is
   *  while the file goes to Calcifer (cl-918). */
  add(files: File[] | PendingImage, point: { x: number; y: number }, dropper?: Dropper, edit?: string, centred = false) {
    // A picture still being made is placed now, or Undo meanwhile would take back the edit before it.
    if (!Array.isArray(files)) return this.lay([files], [{ file: {} }], point, dropper, edit, centred)
    files = this.taken(files)
    if (!files.length) return
    void Promise.all(files.map((file) => readDropped(file, mediaOf(file)))).then((reads) => this.lay(files, reads, point, dropper, edit, centred))
  }

  /** `files` without those that are no picture, video or sound by what the browser calls them, which is said. One it has no word for is Calcifer's to say. */
  private taken(files: File[]): File[] {
    const other = files.filter((file) => file.type && mediaOf(file) === "file")
    if (other.length) told(`Only pictures, videos and sounds can be added, so ${other.map(({ name }) => name).join(", ")} ${other.length === 1 ? "wasn't" : "weren't"}`)
    return files.filter((file) => !other.includes(file))
  }

  private lay(files: (File | PendingImage)[], reads: Read[], point: { x: number; y: number }, dropper: Dropper | undefined, edit: string | undefined, centred: boolean) {
    if (!this.store.active) return reads.forEach(({ file }) => letGo(file))
    const boxes = files.map((file, i) => {
      const { width, height } = reads[i]
      const aspect = "ready" in file ? file.aspect : width && height ? width / height : undefined
      const asset = assetOf("ready" in file ? "image" : mediaOf(file), this.store.files.add(reads[i].file), reads[i])
      const probe = { asset, render: QUIET_RENDER, ui: { aspect } } as NodeRecord
      // As tall as it is drawn, and the room it keeps under it: no box of the drop lies on another, so none of them moves.
      return { file, read: reads[i], asset, aspect, tall: heightFor(probe, CARD_WIDTH) + underOf(probe) }
    })
    const block = tile(boxes.map(({ tall }) => ({ w: CARD_WIDTH, h: tall })), { gapX: GAP, gapY: GAP })
    const left = centred ? point.x - block.w / 2 : point.x - CARD_WIDTH / 2
    const top = centred ? point.y - block.h / 2 : point.y - 16
    const names = boxes.map(({ file, read, asset, aspect, tall }, i) => {
      const here = asset.sha256!
      const at = clampCardBox({ x: Math.round(left + block.at[i].x), y: Math.round(top + block.at[i].y), w: CARD_WIDTH }, tall)
      const bytes = this.bytesOf("ready" in file ? file.ready : file)
      let digest = ""
      let once = ""
      if ("ready" in file) {
        file.ready.then((made) => {
          if (!this.store.active) return
          inMemory.add(made)
          Object.assign(read.file, { picture: URL.createObjectURL(made), file: made })
          this.store.redraw([here])
        }, () => {})
      }
      void read.picturing?.then(() => this.store.redraw([here, digest]))
      return this.store.place<Imported>(
        stemName(file.name) || "file",
        { asset, aspect, naming: files.length === 1 && !dropper },
        at,
        async (clear, write, pushes, _, name) => this.client.import(await this.project(), once, { source: digest, name, at: clear, moves: pushes.moves, placed: pushes.placed }, write),
        (error) => {
          // A locked project says so once it's open again (`Outbox.allowProject`).
          if (!(error instanceof ApiError && error.body.code === "project_locked")) told(file.name, error, { project: this.store.projectId ?? undefined })
        },
        {
          edit,
          bytes: async (signal, again) => {
            once = `import-${crypto.randomUUID()}`
            return (digest = await bytes(signal, again))
          },
          done: (name) => dropper?.saved?.(name),
        },
      )
    })
    dropper?.placed?.(names)
  }

  /** `file`'s bytes with Calcifer, however often it takes: its `sha256:`. A file the project has needs none, unless what it held went (`again`). */
  private bytesOf(file: File | Promise<File>): Bytes {
    let digest: string | undefined
    return async (signal, again) => {
      const [ready, project] = await Promise.all([file, this.project()])
      return listed(ready, project, signal, (signal, told) => inLine(ready.size, async () => {
        const known = (digest ??= await hashFile(ready, signal, (done) => told("reading", done)))
        if (again || !this.store.holdsFile(hexOf(known))) await this.reaching(() => sendFile(this.client, ready, known, signal, (done) => told("sending", done), () => {}, project), signal)
        return known
      }, signal))
    }
  }

  /** A tool dropped at a point: an asset of it, there at once, as wide as what it makes and called what its tool says, `fields` with what it starts with
   *  (a checkpoint dropped is on it). Dropping keeps the current canvas interaction mode. The name it's placed under. */
  addTool(tool: Tool, point: { x: number; y: number }, fields?: Record<string, unknown>): string {
    const bounded = clampCardBox({ x: Math.round(point.x - CARD_WIDTH / 2), y: Math.round(point.y - 16), w: CARD_WIDTH })
    const at = { x: bounded.x, y: bounded.y }
    if (tool.id === CHARACTER_TOOL.id) {
      return this.box("Character", { kind: "image", fields: { node_kind: "image", asset_type: "character", character: initialCharacter() } }, at, "Couldn’t place Character")
    }
    const text = tool.id === TEXT_TOOL.id
    const timeline = tool.fields.some((field) => field.type === "timeline") ? { fps: 24, tracks: [{ clips: [] }] } : undefined
    const called = timeline ? "timeline" : asName(tool.name ?? tool.label)
    const initial = startingFields(tool)
    return this.box(called, { kind: tool.makes, tool: text ? undefined : tool.id, fields: text ? { text: "", node_kind: "text" } : { ...initial, ...fields, node_kind: tool.makes }, timeline }, at, `Couldn't place ${tool.label}`)
  }

  /** An asset that holds these, there at once, with nothing made yet. */
  private box(wanted: string, { kind, tool, fields, timeline }: Pick<Asset, "kind" | "tool" | "fields" | "timeline">, at: Card, failed: string, edit?: string): string {
    const key = `asset-${crypto.randomUUID()}`
    const text = kind === "text"
    const body = { tool: tool ?? "", name: wanted, kind }
    // Made here, it holds none of what its tool's rules choose yet: they're brought in (cl-1281).
    const row: Asset = { name: "", standing: text ? "current" : "missing", kind, noun: kind === "video" ? "take" : "version", tool, versions: 0, last_number: 0, status: "", fields, timeline, chosen: [] }
    return this.store.place(wanted, { asset: row }, at, async (clear, write, pushes, fields) => this.client.newAsset(await this.project(), key, { ...body, fields, at: clear, moves: pushes.moves, placed: pushes.placed }, write), (error) => told(failed, error, { project: this.store.projectId ?? undefined }), { edit })
  }

  /**
   * Boxes copied, laid out as they were and together clear of what's there: their middle at `point`, else beside where they stood. A box of this project
   * is copied with its versions, all of them by one ask; one from elsewhere, or gone since, is made again. All of them are there at once, in the queue like
   * anything else, and one step to undo. The names they're placed under.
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
      (error) => told(`Couldn't copy ${said}`, error, { project: this.store.projectId ?? undefined }),
      { edit, copied: boxes.map(({ from }) => this.store.get(from)!.id) },
    )
    const moved = new Map(boxes.map(({ from }, i) => [nameKey(from), names[i]]))
    names.forEach((name, i) => {
      const copy = this.store.get(name)
      if (!copy?.asset) return
      this.store.patchCreatingAsset(name, { ...copy.asset, fields: mentionsMoved(copy.asset.fields, moved) as Asset["fields"] })
      this.store.copied(this.store.idOf(boxes[i].from)!, copy.id, edit)
    })
    return names
  }

  /** Files from the system's clipboard: each a box near a point, named by what it's called there, in one step. */
  pasteFiles(files: File[], point: { x: number; y: number }) {
    const edit = this.store.newStep(`Pasted ${files.length === 1 ? files[0].name : `${files.length} files`}`)
    this.add(files, point, {}, edit)
  }

  /** Files dropped on a box with no tool: each its next version, shown at once. */
  join(files: File[], name: string) {
    const rec = this.store.get(name)
    const kind = rec?.asset?.kind
    if (!rec || !kind) return
    const fits = files.filter((file) => {
      const other = file.type && file.type.split("/")[0] !== kind
      if (other) told(`${name} is ${indefiniteArticle(kind)} ${kind} box, so it can't take ${file.name}`, undefined, { project: this.store.projectId ?? undefined })
      return !other
    })
    void Promise.all(fits.map((file) => readDropped(file, kind))).then((reads) =>
      reads.forEach((read, i) => {
        if (!this.store.active) return letGo(read.file)
        const { width, height, duration_ms } = read
        this.store.dropVersion(rec.id, fits[i].name, { output: kind, field: kind, width, height, duration_ms }, read, this.bytesOf(fits[i]))
      }),
    )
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
      { asset: assetOf(file.field as MediaKind, file.sha256, {}) },
      at,
      async (clear, write, pushes) => this.client.import(await this.project(), key, { source: file.sha256, name: file.name, at: clear, description, moves: pushes.moves, placed: pushes.placed }, write),
      (error) => told(`Couldn't move ${file.name} out onto the canvas`, error, { project: this.store.projectId ?? undefined }),
      {
        edit,
        copied: from === undefined ? [] : [this.store.idOf(from) ?? []].flat(),
        done: (name, _, made) => {
          if (!file.copy && from !== undefined && number !== undefined) this.store.movedOut(from, number, name, made)
        },
      },
    )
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
        if (said?.length) told(said.join(" "), undefined, { project: id })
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

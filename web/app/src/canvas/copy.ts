import type { Client } from "../api/client"
import type { Asset } from "../api/calcifer"
import type { CanvasStore, CarriedFile } from "./CanvasStore"
import { fieldsOf } from "./controls"
import type { Box } from "./graph"
import { onlyHere } from "./pageFiles"
import { isDraftMode, shownOf, valuesOf } from "./shown"
import { lineOf } from "./text"

/** Draft values for a copied node. */
export type Made = Pick<Asset, "kind" | "tool" | "fields" | "timeline"> & { name: string }

/**
 * A box copied: the take a box being worked on shows, which a paste makes a box of its own; else the box, by its name in this project (`from`), and what
 * makes it. `at` is where it stood, which a paste keeps among the others.
 */
export type CopiedBox = { at: Box } & ({ file: CarriedFile } | { made: Made; from?: string })

// A selection belongs to its open canvas. The system clipboard gets only
// the usual text/image and an opaque marker, never project or take IDs.
const selections = new WeakMap<CanvasStore, { token: string; boxes: CopiedBox[] }>()

/** What `name` is as a copy, where it stands. Being worked on and showing a take, it's that take, unless `whole`. */
export function copyOf(store: CanvasStore, name: string, whole = false): CopiedBox | null {
  const view = store.get(name)
  const asset = view?.asset
  const at = store.poseOf(name)
  if (!view || !asset || !at) return null
  const shown = shownOf(view)
  if (!whole && shown && !shown.absent && !onlyHere(shown.sha256) && view.ui.here && !isDraftMode(view)) {
    const held = store.valueOf(name, "description")
    const description = typeof held === "string" ? held : undefined
    const isChar = Boolean(asset.fields?.character)
    const called =
      shown.number === undefined || !asset.prefixes?.length || (!asset.tool && !isChar)
        ? asset.name
        : isChar && shown.output === "face"
          ? `${asset.name}_${shown.number}_face`
          : `${asset.name}_${shown.number}`
    return { at, file: { sha256: shown.sha256, field: shown.field, name: called, description, from: asset.name } }
  }
  const made = { kind: asset.kind, tool: asset.tool, fields: valuesOf(view) as Asset["fields"], timeline: asset.timeline, name: asset.name }
  return { at, made, from: asset.name }
}

/** The middle of where they stood. */
export function middleOf(boxes: CopiedBox[]): { x: number; y: number } {
  const left = Math.min(...boxes.map(({ at }) => at.x))
  const top = Math.min(...boxes.map(({ at }) => at.y))
  const right = Math.max(...boxes.map(({ at }) => at.x + at.w))
  const bottom = Math.max(...boxes.map(({ at }) => at.y + at.h))
  return { x: (left + right) / 2, y: (top + bottom) / 2 }
}

/** A picture as the system's clipboard takes it, which is PNG. */
async function png(client: Client, path: string): Promise<Blob> {
  const blob = await (await client.transport.fetch(path)).blob()
  if (blob.type === "image/png") return blob
  const bitmap = await createImageBitmap(blob)
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height)
  canvas.getContext("2d")?.drawImage(bitmap, 0, 0)
  return canvas.convertToBlob({ type: "image/png" })
}

/** `names` copied. The system's clipboard gets words, which any browser takes, and a lone picture where this one lets it. Whether there was anything to copy. */
export function copyBoxes(store: CanvasStore, client: Client, names: string[], data: DataTransfer): boolean {
  const boxes = names.flatMap((name) => copyOf(store, name) ?? [])
  if (!boxes.length) return false
  const said = (name: string) => {
    const asset = store.get(name)?.asset
    return (asset && lineOf(valuesOf(store.get(name)), fieldsOf(asset, store.tools.get()))) || name
  }
  const words = names.map(said).join("\n\n")
  const marker = document.createElement("span")
  const token = crypto.randomUUID()
  selections.set(store, { token, boxes })
  marker.dataset.cozySelection = token
  marker.textContent = words
  data.setData("text/html", marker.outerHTML)
  data.setData("text/plain", words)
  const view = names.length === 1 ? store.get(names[0]) : undefined
  const shown = view && shownOf(view)
  if (shown?.field === "image" && !shown.absent && shown.path && store.projectId && navigator.clipboard?.write) {
    const item = new ClipboardItem({
      "image/png": png(client, client.file(store.projectId, shown.path)),
      "text/plain": new Blob([words], { type: "text/plain" }),
      "text/html": new Blob([marker.outerHTML], { type: "text/html" }),
    })
    navigator.clipboard.write([item]).catch(() => {})
  }
  return true
}

/** A known Canvas paste must never fall through to importing its accompanying PNG. */
export function ownCopy(store: CanvasStore, data: DataTransfer): CopiedBox[] | null {
  const token = /data-cozy-selection="([a-f0-9-]{36})"/i.exec(data.getData("text/html"))?.[1]
  if (!token) return null
  const copy = selections.get(store)
  return copy?.token === token ? copy.boxes : []
}

import { type ChosenSetting, STANDARD_RATIOS, type ToolField } from "../api/calcifer"
import { isIdentityCrop, parseEditFrame } from "./cropMath"
import { ratioWords } from "./ratios"
import { ratioOf } from "./shown"

/** What the rewriter read from a box's words for `field`, and whether a render sends it: not once it's set by hand. */
export interface Read extends ChosenSetting {
  field: ToolField
  byHand: unknown
}

/** 3840 × 2160 are 7.91 megapixels, which everybody calls 8. */
const size = (value: unknown) => {
  const whole = Math.round(Number(value))
  return `${whole && Math.abs(Number(value) - whole) < 0.1 ? whole : Math.round(Number(value) * 100) / 100} MP`
}

/** The settings that `rewrite` read from the words, of those `fields` a rewriter may read. A shape or a moved frame goes before the original's
 * size, so with one of them only its megapixels are left. */
export function readOf(rewrite: { inferred_params?: Record<string, ChosenSetting> } | undefined, fields: readonly ToolField[], valueOf: (field: string) => unknown): Read[] {
  const frame = parseEditFrame(valueOf("edit_frame"))
  const shaped = (frame && !isIdentityCrop(frame)) || fields.some((held) => held.type === "shape" && (valueOf(held.field) ?? rewrite?.inferred_params?.[held.field]?.value))
  return Object.entries(rewrite?.inferred_params ?? {}).flatMap(([name, read]) => {
    const field = fields.find((held) => held.field === name && held.inferable)
    return field && read.value !== null ? [{ ...read, original: shaped ? undefined : read.original, field, byHand: valueOf(name) ?? undefined }] : []
  })
}

/** `Same size as the original, 1920 × 1080`, `4 MP, the most this model makes`, `1:1`. */
export function readWords({ field, value, original, nearest }: Read): string {
  if (field.type === "shape") return ratioWords(value as string)
  const most = field.max ?? Math.max(...(field.options ?? []).map(Number))
  const only = nearest ? `, the ${value === most ? "most" : value === field.min ? "least" : "nearest"} this model makes` : ""
  return original && !nearest ? `Same size as the original, ${original[0]} × ${original[1]}` : `${size(value)}${only}`
}

/** What goes out instead of `read` once its words are set aside: the usual size, or the `shape` the box would have without them. */
export function usualOf({ field }: Read, shape: number | undefined): unknown {
  if (field.type !== "shape") return field.usual ?? 4
  const ratio = shape ?? ratioOf(field.usual) ?? 1
  return STANDARD_RATIOS.find((standard) => Math.abs(ratioOf(standard)! / ratio - 1) < 0.005) ?? `${Math.round(ratio * 1000)}:1000`
}

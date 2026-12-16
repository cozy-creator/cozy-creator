import { STANDARD_RATIOS } from "../api/calcifer"
import { ratioOf } from "./shown"

const off = (ratio: number, shape: string) => Math.abs(Math.log(ratio / ratioOf(shape)!))
const gcd = (a: number, b: number): number => (b ? gcd(b, a % b) : a)

/** Whole ratios up to 10:10, simplest first, used only when no `STANDARD_RATIOS` entry satisfies `fits`. */
const FALLBACK_WHOLE = Array.from({ length: 100 }, (_, at) => [Math.floor(at / 10) + 1, (at % 10) + 1])
  .filter(([w, h]) => gcd(w, h) === 1)
  .sort((a, b) => a[0] + a[1] - (b[0] + b[1]))
  .map(([w, h]) => `${w}:${h}`)

const decimal = (ratio: number) => (ratio >= 1 ? `${ratio.toFixed(2)}:1` : `1:${(1 / ratio).toFixed(2)}`)

/** A ratio as people say it: snaps any valid numeric ratio to the nearest `STANDARD_RATIOS` entry that
 *  satisfies `fits`, falling back to the nearest simplest whole ratio only when no standard ratio fits.
 *  Text that isn't a ratio is returned as-is. */
export function ratioWords(value: number | string, fits: (ratio: number) => boolean = () => true): string {
  const ratio = typeof value === "number" ? value : ratioOf(value)
  if (!ratio || !Number.isFinite(ratio)) return String(value)
  const standard = STANDARD_RATIOS.filter((shape) => fits(ratioOf(shape)!))
  if (standard.length) {
    return standard.reduce((best, shape) => (off(ratio, shape) < off(ratio, best) ? shape : best))
  }
  const whole = FALLBACK_WHOLE.filter((shape) => fits(ratioOf(shape)!))
  if (whole.length) {
    return whole.reduce((best, shape) => (off(ratio, shape) < off(ratio, best) ? shape : best))
  }
  return decimal(ratio)
}

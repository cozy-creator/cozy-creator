/** An amount to the cent: what was spent, a balance. */
export const usd = (micros: number) => `$${(micros / 1e6).toFixed(2)}`

/** A price an hour as the CLI says it (`usd_an_hour` in crates/api): `$1.44`, or `$1.441` where it has a tenth of a cent. Never less than it
 *  is: nobody pays more than they were shown (Paul, 12-26). */
export function usdAnHour(micros: number): string {
  const mills = Math.ceil(micros / 1000)
  return `$${(mills / 1000).toFixed(mills % 10 ? 3 : 2)}`
}

/** Bytes as Paul writes them, in the binary units GPUs are sold in: `24GB`, `4.3GB`, `340MB`. */
export const bytes = (n: number): string => scaled(n, 1024)

/** Bytes on a disk, decimal as disks are sold and as the terminal says them (cl-1084): `50 GB`, `1.2 TB`. */
export const diskBytes = (n: number): string => scaled(n, 1000, " ")

function scaled(n: number, step: number, gap = ""): string {
  const units = ["B", "KB", "MB", "GB", "TB", "PB"]
  let value = n
  let unit = 0
  while (value >= step && unit < units.length - 1) {
    value /= step
    unit += 1
  }
  if (unit === 0) return `${n}${gap}B`
  return `${value < 10 ? value.toFixed(1).replace(/\.0$/, "") : value.toFixed(0)}${gap}${units[unit]}`
}

/** A span of seconds as Paul writes it: `41s`, `3m 12s`, `5m`, `2h 5m`, `1d 4h`. */
export function span(s: number): string {
  const whole = Math.max(0, Math.floor(s))
  if (whole < 60) return `${whole}s`
  const two = (big: number, unit: string, small: number, of: string) => `${big}${unit}${small ? ` ${small}${of}` : ""}`
  if (whole < 3600) return two(Math.floor(whole / 60), "m", whole % 60, "s")
  if (whole < 86400) return two(Math.floor(whole / 3600), "h", Math.floor((whole % 3600) / 60), "m")
  return two(Math.floor(whole / 86400), "d", Math.floor((whole % 86400) / 3600), "h")
}

const AGO = new Intl.RelativeTimeFormat("en", { numeric: "auto" })
const AGES = [["month", 30 * 86_400_000], ["week", 7 * 86_400_000], ["day", 86_400_000], ["hour", 3_600_000]] as const

/** How long ago, roughly: `3 weeks ago`, `yesterday`, `5 hours ago`. */
export function ago(ms: number): string {
  const [unit, each] = AGES.find(([, each]) => ms >= each) ?? ["hour", 3_600_000]
  return ms < 3_600_000 ? "within the hour" : AGO.format(-Math.floor(ms / each), unit)
}

/** Time still to go, as a span says it, to the minute past 90 s: `40s left`, `6m left`, `2h 5m left`. */
export function leftWords(s: number): string {
  if (s < 90) return `${Math.max(1, Math.round(s))}s left`
  const minutes = Math.round(s / 60)
  return minutes < 90 ? `${minutes}m left` : `${span(minutes * 60)} left`
}

/** `about 40 s`, `about 6 min`, `about 1.5 h`: as Calcifer says a time. */
export function about(ms: number): string {
  const seconds = ms / 1000
  if (seconds < 90) return `about ${Math.max(1, Math.round(seconds))} s`
  if (seconds < 90 * 60) return `about ${Math.round(seconds / 60)} min`
  return `about ${(seconds / 3600).toFixed(1)} h`
}

/** A place in a line: `1st`, `2nd`, `3rd`, `11th`, `22nd`. */
export function ordinal(n: number): string {
  const teen = n % 100 >= 11 && n % 100 <= 13
  return `${n}${teen ? "th" : ["th", "st", "nd", "rd"][n % 10] ?? "th"}`
}

/** A short time: milliseconds, tenths of a second under a minute, then a span. */
export const ms = (value: number) => (value < 1000 ? `${Math.round(value)}ms` : value < 60_000 ? `${(value / 1000).toFixed(1)}s` : span(value / 1000))

export const when = (at: number) => new Date(at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })

/** A Hub timestamp as a person reads it ("Nov 12, 2026, 10:04 AM"), never its raw ISO; what doesn't parse stays as it came. */
export const stamp = (iso: string) => {
  const at = Date.parse(iso)
  return Number.isNaN(at) ? iso : when(at)
}

/** A name as people read it: first-party names drop their `_/`. */
export const shown = (name: string) => name.replace(/^_\//, "")

/** Progress fraction in [0, 1], capped at 0.99 whenever `done < total` so incomplete work never displays 100%. */
export function incompleteFraction(done: number, total: number): number | undefined {
  if (!(total > 0)) return undefined
  if (done >= total) return 1
  if (done <= 0) return 0
  return Math.min(0.99, done / total)
}

/** Whole percentage in [0, 100], capped at 99 whenever `fraction < 1` so incomplete progress never rounds up to 100%. */
export function percentOf(fraction: number): number {
  if (!Number.isFinite(fraction) || fraction <= 0) return 0
  if (fraction >= 1) return 100
  return Math.min(99, Math.floor(fraction * 100))
}

/** A value as text, with no file's hash in it: the hash is never shown. */
export function masked(value: unknown): string {
  return JSON.stringify(value, (_, held) => (typeof held === "string" && /^sha256:[0-9a-f]{16,}/i.test(held) ? "(a file)" : held), 2) ?? ""
}

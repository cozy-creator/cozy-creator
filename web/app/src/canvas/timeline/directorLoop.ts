import type { DirectorLoopCandidateFilm, DirectorLoopView } from "../../api/calcifer"

/** Format micro-USD as plain-sight currency (`$0.15`, `$1.25`, `$0.00`). */
export function formatUsdMicros(micros: number): string {
  const safe = Number.isFinite(micros) && micros > 0 ? micros : 0
  const dollars = safe / 1_000_000
  return `$${dollars.toFixed(2)}`
}

/** Format micro-USD as editable numeric input value (`"0.60"`). */
export function usdMicrosToInput(micros: number): string {
  const safe = Number.isFinite(micros) && micros > 0 ? micros : 0
  return (safe / 1_000_000).toFixed(2)
}

/** Parse a user-edited USD cap string (`"0.50"`, `"$1.25"`, `"2"`) into micro-USD, or `null` if invalid. */
export function parseUsdInputToMicros(raw: string): number | null {
  const cleaned = raw.trim().replace(/^\$/, "").trim()
  if (!cleaned || !/^\d+(?:\.\d{0,6})?$/.test(cleaned)) return null
  const parsed = Number(cleaned)
  if (!Number.isFinite(parsed) || parsed < 0) return null
  return Math.round(parsed * 1_000_000)
}

export interface ApprovalSummary {
  shotLabels: string[]
  shotsText: string
  maxRendersText: string
  estimatedCostText: string
  defaultCapInput: string
  editableCap: boolean
}

/** Build the plain-sight approval summary shown BEFORE clicking Start (never hidden in a tooltip). */
export function describeApprovalSummary(loop: DirectorLoopView): ApprovalSummary {
  const shotLabels = loop.shots.map((s) => (s.label?.trim() ? `${s.label.trim()} (${s.id})` : s.id))
  const shotsText = shotLabels.length > 0 ? shotLabels.join(", ") : "No shots selected"
  const retryWord = loop.max_retries_per_shot === 1 ? "retry" : "retries"
  const maxRendersText = `At most ${loop.max_renders} render${loop.max_renders === 1 ? "" : "s"} (up to ${loop.max_retries_per_shot} ${retryWord}/shot)`
  const estimatedCostText = loop.is_local_machine
    ? "No cost on this computer ($0 local GPU)"
    : loop.target_machine
      ? `~${formatUsdMicros(loop.estimated_per_render_usd_micros)} / render on ${loop.target_machine}`
      : `~${formatUsdMicros(loop.estimated_per_render_usd_micros)} / render (requires a ready GPU machine; never rents)`
  return {
    shotLabels,
    shotsText,
    maxRendersText,
    estimatedCostText,
    defaultCapInput: usdMicrosToInput(loop.is_local_machine ? 0 : loop.default_max_usd_micros),
    editableCap: !loop.is_local_machine,
  }
}

/** Plain-sight budget & render progress summary while running, pausing, paused, or finished. */
export function describeBudgetProgress(loop: DirectorLoopView): string {
  const renders = `${loop.renders_used}/${loop.max_renders} renders`
  if (loop.is_local_machine) {
    return `${renders} · No cost on this computer`
  }
  const spent = formatUsdMicros(loop.spent_usd_micros)
  const cap = formatUsdMicros(loop.max_usd_micros)
  if (loop.in_flight_reserved_usd_micros > 0) {
    return `${renders} · ${spent} spent (+${formatUsdMicros(loop.in_flight_reserved_usd_micros)} reserved) / ${cap} cap`
  }
  return `${renders} · ${spent} / ${cap} cap`
}

/** Group side-by-side candidate films by shot ID preserving attempt order. */
export function groupCandidateFilmsByShot(
  films: readonly DirectorLoopCandidateFilm[] | undefined,
): Array<{ shotId: string; films: DirectorLoopCandidateFilm[] }> {
  if (!films || films.length === 0) return []
  const byShot = new Map<string, DirectorLoopCandidateFilm[]>()
  for (const film of films) {
    const list = byShot.get(film.shot_id)
    if (list) list.push(film)
    else byShot.set(film.shot_id, [film])
  }
  return Array.from(byShot.entries()).map(([shotId, list]) => ({
    shotId,
    films: [...list].sort((a, b) => a.attempt - b.attempt),
  }))
}

export function canStartLoop(loop: DirectorLoopView, capInput: string): boolean {
  if (loop.status !== "proposed" || loop.shots.length === 0) return false
  if (loop.is_local_machine) return true
  const parsed = parseUsdInputToMicros(capInput)
  return parsed !== null && parsed > 0
}

export function canPauseLoop(loop: DirectorLoopView): boolean {
  return loop.status === "running"
}

export function canResumeLoop(loop: DirectorLoopView): boolean {
  return loop.status === "paused"
}

export function canStopLoop(loop: DirectorLoopView): boolean {
  return loop.status === "running" || loop.status === "pausing" || loop.status === "paused"
}

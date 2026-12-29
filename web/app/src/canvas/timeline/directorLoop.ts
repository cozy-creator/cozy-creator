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
  mayRewriteScriptsText: string
  maxRendersText: string
  estimatedCostText: string
  overrunNote: string | null
  defaultCapInput: string
  editableCap: boolean
}

/** Build the plain-sight approval summary shown BEFORE clicking Start (never hidden in a tooltip). */
export function describeApprovalSummary(loop: DirectorLoopView): ApprovalSummary {
  const shotLabels = loop.shots.map((s) => (s.label?.trim() ? `${s.label.trim()} (${s.id})` : s.id))
  const shotsText = shotLabels.length > 0 ? shotLabels.join(", ") : "No shots selected"
  const mayRewriteScriptsText =
    shotLabels.length > 0
      ? `May rewrite scripts of: ${shotsText}`
      : "No shots selected"
  const retryWord = loop.max_retries_per_shot === 1 ? "retry" : "retries"
  const maxRendersText = `At most ${loop.max_renders} render${loop.max_renders === 1 ? "" : "s"} (up to ${loop.max_retries_per_shot} ${retryWord}/shot)`
  const estimatedCostText = loop.is_local_machine
    ? loop.target_machine && loop.target_machine !== "local"
      ? `No cost on ${loop.target_machine}`
      : "No cost on this computer ($0 local GPU)"
    : !loop.target_machine
      ? "Not known: no GPU machine is ready, and this never rents one"
      : loop.estimated_per_render_usd_micros == null
        ? `Not known: nothing says yet how long a render takes on ${loop.target_machine}`
        : `~${formatUsdMicros(loop.estimated_per_render_usd_micros)} / render on ${loop.target_machine}`
  const overrunNote = loop.is_local_machine
    ? null
    : "A render that's under way isn't stopped at this sum. It's looked at before each render, cutout and answer of Qwen4."
  return {
    shotLabels,
    shotsText,
    mayRewriteScriptsText,
    maxRendersText,
    estimatedCostText,
    overrunNote,
    defaultCapInput: loop.is_local_machine ? "0.00" : loop.default_max_usd_micros == null ? "" : usdMicrosToInput(loop.default_max_usd_micros),
    editableCap: !loop.is_local_machine,
  }
}

export interface CandidateFilmMedia {
  readonly videoPath: string | null
  readonly videoUrl: string | null
  readonly thumbUrl: string | null
  readonly videoSha256: string | null
}

/** Resolve playable video path/URL and poster thumbnail URL for a side-by-side candidate take card. */
export function candidateFilmMedia(
  projectId: string,
  film: DirectorLoopCandidateFilm,
): CandidateFilmMedia {
  const sha = film.video_sha256 ?? null
  const hex = sha ? sha.replace(/^sha256:/, "") : null
  const proj = encodeURIComponent(projectId)
  const thumbUrl = film.thumb_url ?? (hex ? `/v1/projects/${proj}/thumbs/${hex}?w=320` : null)
  const videoPath = film.video_path ?? null
  const videoUrl =
    film.video_url ??
    (videoPath
      ? `/v1/projects/${proj}/${videoPath.split("/").map(encodeURIComponent).join("/")}`
      : null)
  return { videoPath, videoUrl, thumbUrl, videoSha256: sha }
}

/** Plain-sight budget & render progress summary while running, pausing, paused, or finished. */
export function describeBudgetProgress(loop: DirectorLoopView): string {
  const renders = `${loop.renders_used}/${loop.max_renders} renders`
  if (loop.is_local_machine) {
    return `${renders} · No cost`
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

/** Where a paused loop could go on, its own machine being gone: what it says of that, and whether a sum has to be given first. */
export function describeOtherMachine(loop: DirectorLoopView): { name: string; costText: string; needsSum: boolean } | null {
  const other = loop.status === "paused" ? loop.other_machine : null
  if (!other) return null
  if (other.usd_micros_per_hour == null) return { name: other.name, costText: `No cost on ${other.name}`, needsSum: false }
  const each =
    other.estimated_per_render_usd_micros == null
      ? "how long a render takes there isn't known yet"
      : `~${formatUsdMicros(other.estimated_per_render_usd_micros)} / render`
  return { name: other.name, costText: `${formatUsdMicros(other.usd_micros_per_hour)} an hour, ${each}`, needsSum: loop.max_usd_micros === 0 }
}

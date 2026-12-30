import type { DirectorLoopCandidateFilm, DirectorLoopView } from "../../api/calcifer"
import { about } from "../../panels/format"

export interface ApprovalSummary {
  shotsText: string
  mayRewriteScriptsText: string
  limitText: string
  timeText: string
}

/** A machine as a person reads it. */
const machineName = (name: string) => (name === "local" ? "this computer" : name)

const capital = (words: string) => words.charAt(0).toUpperCase() + words.slice(1)

/** Build the plain-sight approval summary shown BEFORE clicking Start (never hidden in a tooltip). */
export function describeApprovalSummary(loop: DirectorLoopView): ApprovalSummary {
  const shotsText = loop.shots.map((s) => (s.label?.trim() ? `${s.label.trim()} (${s.id})` : s.id)).join(", ") || "No shots selected"
  const tries = loop.max_retries_per_shot
  const again = tries === 0 ? "no second tries" : tries === 1 ? "one second try per shot" : `${tries} more tries per shot`
  const each = loop.shots.map((s) => `${s.label?.trim() || s.id} ${about(s.render_ms ?? 0)}`).join(", ")
  const parts = loop.shots.length > 1 ? `: ${each}${loop.answers_counted ? ", and Qwen4's looks" : ""}` : loop.answers_counted ? " with Qwen4's looks" : ""
  const onTop = [!loop.answers_counted && "Qwen4's looks", tries > 0 && "second tries"].filter(Boolean).join(" and ")
  return {
    shotsText,
    mayRewriteScriptsText: loop.shots.length > 0 ? `Qwen4 may change the words of: ${shotsText}` : shotsText,
    limitText: `${loop.max_renders} render${loop.max_renders === 1 ? "" : "s"} (${again})`,
    timeText: !loop.target_machine
      ? "Not known yet: no GPU machine is ready, and this never rents one"
      : loop.left_ms == null
        ? `Not known yet on ${machineName(loop.target_machine)}`
        : `${capital(about(loop.left_ms))} on ${machineName(loop.target_machine)}${parts}.${onTop && ` Longer with ${onTop}.`}`,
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

/** The renders that are used, and while it goes on how long those take that are left. */
export function describeProgress(loop: DirectorLoopView): string {
  const renders = `${loop.renders_used}/${loop.max_renders} renders`
  if (loop.status !== "running" && loop.status !== "pausing" && loop.status !== "paused") return renders
  const left = leftText(loop, loop.left_ms)
  return left ? `${renders} · ${left}` : renders
}

/** Null: each shot has a film, and how long they're looked at isn't known. */
const leftText = (loop: DirectorLoopView, ms: number | null | undefined) =>
  ms === 0 ? null : ms == null ? "time left not known yet" : `${about(ms)} ${loop.answers_counted ? "left" : "of rendering left"}`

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

export function canStartLoop(loop: DirectorLoopView): boolean {
  return loop.status === "proposed" && loop.shots.length > 0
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

/** Where a paused loop could go on, its own machine being gone, and how long what's left takes there. */
export function describeOtherMachine(loop: DirectorLoopView): { name: string; timeText: string | null } | null {
  const other = loop.status === "paused" ? loop.other_machine : null
  return other ? { name: other.name, timeText: leftText(loop, other.left_ms) } : null
}

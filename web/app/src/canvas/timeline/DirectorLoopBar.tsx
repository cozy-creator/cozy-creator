import { useEffect, useMemo, useRef, useState } from "react"
import type { DirectorLoopCandidateFilm, DirectorLoopView } from "../../api/calcifer"
import type { Client } from "../../api/client"
import type { Playback } from "../../api/transport"
import {
  canPauseLoop,
  canResumeLoop,
  canStartLoop,
  canStopLoop,
  candidateFilmMedia,
  describeApprovalSummary,
  describeBudgetProgress,
  groupCandidateFilmsByShot,
  parseUsdInputToMicros,
} from "./directorLoop"
import "./DirectorLoopBar.css"

function CandidateTakePreview({
  client,
  projectId,
  film,
}: {
  client: Client
  projectId: string
  film: DirectorLoopCandidateFilm
}) {
  const media = useMemo(() => candidateFilmMedia(projectId, film), [projectId, film])
  const thumbPath = useMemo(
    () => (media.videoSha256 ? client.thumb(projectId, media.videoSha256) : media.thumbUrl),
    [client, media.thumbUrl, media.videoSha256, projectId],
  )
  const videoRef = useRef<HTMLVideoElement>(null)
  const [posterUrl, setPosterUrl] = useState<string | undefined>(undefined)

  useEffect(() => {
    let active = true
    let timer: ReturnType<typeof setTimeout> | undefined
    if (!thumbPath) {
      setPosterUrl(undefined)
      return
    }
    const probe = async (attemptsLeft: number) => {
      try {
        const res = await client.transport.fetch(thumbPath, { method: "HEAD" })
        if (!active) return
        if (res.status === 202 && attemptsLeft > 0) {
          timer = setTimeout(() => void probe(attemptsLeft - 1), 250)
          return
        }
        if (res.ok && res.status === 200) {
          const src = await client.transport.src(thumbPath)
          if (active) setPosterUrl(src)
        }
      } catch {
        if (active) setPosterUrl(undefined)
      }
    }
    void probe(12)
    return () => {
      active = false
      if (timer) clearTimeout(timer)
    }
  }, [client, thumbPath])

  useEffect(() => {
    const el = videoRef.current
    if (!el || !media.videoUrl) return
    let active = true
    let playback: Playback | null = null
    void client.transport
      .play(media.videoUrl, el)
      .then((opened) => {
        if (!active) {
          opened.stop()
          return
        }
        playback = opened
      })
      .catch(() => {
        // Poster thumbnail remains visible if browser/transport cannot open video preview
      })
    return () => {
      active = false
      playback?.stop()
    }
  }, [client, media.videoUrl])

  if (media.videoUrl) {
    return (
      <div className="dl-take-media">
        <video
          ref={videoRef}
          className="dl-take-video"
          controls
          muted
          playsInline
          preload="auto"
          poster={posterUrl}
        />
      </div>
    )
  }
  if (posterUrl) {
    return (
      <div className="dl-take-media">
        <img className="dl-take-thumb" src={posterUrl} alt={`Attempt ${film.attempt} preview`} />
      </div>
    )
  }
  return null
}

export interface DirectorLoopBarProps {
  client: Client
  projectId: string
  boxName: string
  loop: DirectorLoopView
  onChange?: (next: DirectorLoopView) => void
  onStopped?: () => void
  onChosenFilm?: (shotId: string, filmId: string) => void
}

/**
 * Standalone approval, live budget/progress, Pause/Stop/"Go on", and side-by-side take comparison
 * bar strictly for a video box's Director Chat (`cl-1848` Part 2).
 */
export function DirectorLoopBar({
  client,
  projectId,
  boxName,
  loop,
  onChange,
  onStopped,
  onChosenFilm,
}: DirectorLoopBarProps) {
  const approval = useMemo(() => describeApprovalSummary(loop), [loop])
  const [capInput, setCapInput] = useState(approval.defaultCapInput)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    setCapInput(approval.defaultCapInput)
  }, [loop.proposal_id, approval.defaultCapInput])

  const groupedCandidates = useMemo(
    () => groupCandidateFilmsByShot(loop.candidate_films),
    [loop.candidate_films],
  )

  const handleStart = async () => {
    if (busy || !canStartLoop(loop, capInput)) return
    const maxUsdMicros = loop.is_local_machine ? 0 : parseUsdInputToMicros(capInput)
    if (maxUsdMicros === null) {
      setError("Enter a valid USD cap (for example 0.50).")
      return
    }
    setBusy(true)
    setError(null)
    try {
      const next = await client.startDirectorLoop(projectId, boxName, {
        proposal_id: loop.proposal_id,
        max_usd_micros: maxUsdMicros,
      })
      onChange?.(next)
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not start director loop.")
    } finally {
      setBusy(false)
    }
  }

  const handlePause = async () => {
    if (busy || !canPauseLoop(loop)) return
    setBusy(true)
    setError(null)
    try {
      const next = await client.pauseDirectorLoop(projectId, boxName)
      onChange?.(next)
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not pause director loop.")
    } finally {
      setBusy(false)
    }
  }

  const handleResume = async () => {
    if (busy || !canResumeLoop(loop)) return
    setBusy(true)
    setError(null)
    try {
      const next = await client.resumeDirectorLoop(projectId, boxName, {})
      onChange?.(next)
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not resume director loop.")
    } finally {
      setBusy(false)
    }
  }

  const handleStop = async () => {
    if (busy || !canStopLoop(loop)) return
    setBusy(true)
    setError(null)
    try {
      await client.stopDirector(projectId, boxName)
      onStopped?.()
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not stop director loop.")
    } finally {
      setBusy(false)
    }
  }

  const handleChooseFilm = async (shotId: string, filmId: string) => {
    if (busy) return
    setBusy(true)
    setError(null)
    try {
      await client.chooseShotFilm(projectId, boxName, filmId)
      onChosenFilm?.(shotId, filmId)
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not select take.")
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="dl-bar" data-director-loop-status={loop.status} aria-label="Autonomous Director Loop">
      <div className="dl-head">
        <span className="dl-title">
          {loop.status === "proposed"
            ? "Director loop proposal"
            : loop.status === "running"
              ? loop.current_shot_id
                ? `Directing ${loop.current_shot_id}`
                : "Director loop running"
              : loop.status === "pausing"
                ? "Pausing after current shot"
                : loop.status === "paused"
                  ? "Director loop paused"
                  : loop.status === "budget_reached"
                    ? "Director loop reached budget"
                    : loop.status === "needs_choice"
                      ? "Choose a take"
                      : loop.status === "completed"
                        ? "Director loop completed"
                        : "Director loop stopped"}
        </span>
        {loop.status !== "proposed" && (
          <span className="dl-status">{describeBudgetProgress(loop)}</span>
        )}
      </div>

      {loop.status === "proposed" && (
        <div className="dl-scope">
          {loop.rationale && <div className="dl-msg">{loop.rationale}</div>}
          <div className="dl-row">
            <span className="dl-label">Shots:</span>
            <span data-testid="director-loop-shots">{approval.shotsText}</span>
          </div>
          <div className="dl-row" data-testid="director-loop-rewrite-disclosure">
            <span className="dl-note">{approval.mayRewriteScriptsText}</span>
          </div>
          <div className="dl-row">
            <span className="dl-label">Limit:</span>
            <span data-testid="director-loop-max-renders">{approval.maxRendersText}</span>
          </div>
          <div className="dl-row">
            <span className="dl-label">Estimated cost:</span>
            <span data-testid="director-loop-estimate">{approval.estimatedCostText}</span>
          </div>
          {approval.overrunNote && (
            <div className="dl-row" data-testid="director-loop-overrun-note">
              <span className="dl-note">{approval.overrunNote}</span>
            </div>
          )}
          {approval.editableCap && (
            <div className="dl-row">
              <label className="dl-cap-field">
                <span className="dl-label">Max spend (USD):</span>
                <span>$</span>
                <input
                  className="dl-cap-input"
                  type="text"
                  inputMode="decimal"
                  aria-label="Max spend in USD"
                  value={capInput}
                  disabled={busy}
                  onChange={(e) => setCapInput(e.target.value)}
                />
              </label>
            </div>
          )}
          <div className="dl-actions">
            <button
              type="button"
              className="dl-btn dl-btn-primary"
              disabled={busy || !canStartLoop(loop, capInput)}
              onClick={handleStart}
            >
              Start loop
            </button>
          </div>
        </div>
      )}

      {loop.status !== "proposed" && (
        <>
          {loop.status_message && <div className="dl-msg">{loop.status_message}</div>}
          <div className="dl-actions">
            {canPauseLoop(loop) && (
              <button type="button" className="dl-btn" disabled={busy} onClick={handlePause}>
                Pause after this shot
              </button>
            )}
            {canResumeLoop(loop) && (
              <button
                type="button"
                className="dl-btn dl-btn-primary"
                disabled={busy}
                onClick={handleResume}
              >
                Go on
              </button>
            )}
            {canStopLoop(loop) && (
              <button
                type="button"
                className="dl-btn dl-btn-danger"
                disabled={busy}
                onClick={handleStop}
              >
                Stop now
              </button>
            )}
          </div>
        </>
      )}

      {groupedCandidates.length > 0 && (
        <div className="dl-compare" data-testid="director-loop-candidates">
          {groupedCandidates.map(({ shotId, films }) => (
            <div key={shotId}>
              <div className="dl-label">Takes for {shotId}</div>
              <div className="dl-compare-grid">
                {films.map((film) => (
                  <div
                    key={film.film_id}
                    className={`dl-take-card ${film.plays ? "playing" : ""}`}
                  >
                    <CandidateTakePreview client={client} projectId={projectId} film={film} />
                    <strong>
                      Attempt {film.attempt} {film.plays ? "(playing)" : ""}
                    </strong>
                    {film.diagnosis && <div className="dl-take-diag">{film.diagnosis}</div>}
                    <button
                      type="button"
                      className="dl-btn"
                      disabled={busy || film.plays}
                      onClick={() => handleChooseFilm(shotId, film.film_id)}
                    >
                      {film.plays ? "Selected" : "Choose this take"}
                    </button>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
      )}

      {error && (
        <div className="dl-msg" role="alert">
          {error}
        </div>
      )}
    </section>
  )
}

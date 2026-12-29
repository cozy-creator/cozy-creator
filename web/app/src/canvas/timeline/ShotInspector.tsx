import { type ChangeEvent, type CSSProperties, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react"
import { createPortal } from "react-dom"
import type { ShotFilm, WillMake } from "../../api/calcifer"
import { useSignal } from "../../ui/signal"
import type { CanvasStore } from "../CanvasStore"
import { MentionText, type ExtraMentionOption } from "../MentionText"
import { lookupTool } from "../autoRoute"
import { GoneChoice } from "../GoneChoice"
import { goneChoices } from "../inferredParams"
import { baseOf, formatFramePoint, framePointOf, framePointToken, stripRolePrefix } from "../ranges"
import { shownOf } from "../shown"
import { Thumb } from "../Media"
import { ReferenceTray } from "./ReferenceTray"
import { downstreamShots, startKeyframeOf, wouldCreateCycle, type DependencyGraph } from "./timelineGraph"
import {
  adjoiningSeams,
  clipsForShot,
  editSourcesUnder,
  filmsForShot,
  formatDurationClean,
  isEditShot,
  MAX_KEYFRAMES_PER_SHOT,
  MIN_RECOMMENDED_SHOT_FRAMES,
  parseShotFrameRef,
  playingFilmForShot,
  rateOf,
  shotById,
  shotColorIndex,
  shotDisplayLabel,
  shotNameKey,
  type FrameSelector,
  type Shot,
  type ShotEditMode,
  type ShotBuildStatus,
  type ShotRef,
  type TimelineClip,
  type VideoPlanV2,
} from "./videoPlan"
import { shotButton } from "./renderButtons"

export interface ShotInspectorProps {
  readonly plan: VideoPlanV2
  readonly shot: Shot
  readonly clip?: TimelineClip | null
  readonly films: readonly ShotFilm[]
  readonly assetName: string
  readonly store: CanvasStore
  readonly graph: DependencyGraph
  readonly status: ShotBuildStatus
  readonly waitingOn: readonly string[]
  readonly canRender: boolean
  readonly willMake: WillMake | null | undefined
  readonly currentFrame: number
  readonly focusPrompt?: boolean
  readonly missingMentions: string[]
  readonly selectedKfIndex: number | null
  readonly onSelectKf: (index: number | null) => void
  readonly onPromptDraft: (prompt: string) => void
  readonly onPromptSave: () => void
  readonly onRenameLabel: (label: string) => void
  readonly onChooseEdit: (kind: ShotEditMode) => void
  readonly onSelectSlice: (clipId: string) => void
  readonly onMakeIndependent: (clipId: string) => void
  readonly onToggleSeam: (prevClipId: string, nextClipId: string) => void
  readonly onClearContinueFrom?: (shotId: string) => void
  readonly onAddRef: (ref: ShotRef) => void
  readonly onRemoveRef: (index: number) => void
  readonly onUpdateRefSelector: (ref: ShotRef, selector: FrameSelector) => void
  readonly onSwapRefWithPicture: (ref: ShotRef, pictureMention: string) => void
  readonly refSaving?: boolean
  readonly onPinKeyframeImage: (imageMention: string, atS: number) => void
  readonly onUpdateKeyframeTime: (index: number, atS: number) => void
  readonly onRemoveKeyframe: (index: number) => void
  readonly onJumpToShotFrame: (shotId: string, selector: FrameSelector) => void
  readonly onJumpToShot: (shotId: string) => void
  readonly onRenderShot: (shotId: string, makes?: string[]) => void
  readonly onHoverRender: (hovering: boolean) => void
  readonly onChooseFilm?: (filmId: string) => void
  readonly onDeleteFilm?: (filmId: string) => void
  readonly onDeleteClip: (clipId: string) => void
  readonly onDeleteShot?: (shotId: string) => void
  readonly onClose: () => void
}

function formatSliceRange(clip: TimelineClip, fps: number): string {
  const fmt = (f: number) => {
    const s = f / fps
    const m = Math.floor(s / 60)
    const r = Math.floor(s % 60)
    return `${m}:${String(r).padStart(2, "0")}`
  }
  return `${fmt(clip.at)}–${fmt(clip.at + (clip.out - clip.in))}`
}

function statusTextOf(status: ShotBuildStatus): string {
  switch (status) {
    case "ready":
      return "Ready"
    case "stale":
      return "Made for earlier words"
    case "rendering":
      return "Rendering"
    case "queued":
      return "Queued"
    case "failed":
      return "Failed"
    case "waiting":
      return "Waiting"
    case "draft":
    default:
      return "Unrendered"
  }
}

/**
 * Per-Shot Inspector (`cl-1847`):
 * Shows the shot's script, References, seam Hard Cut vs Continue toggle, split-slice pills,
 * Keyframes with direct image/shot pinning, per-shot rendered films (`asset.films`), and
 * single-shot render/regenerate.
 */
export function ShotInspector({
  plan,
  shot,
  clip,
  films,
  assetName,
  store,
  graph,
  status,
  waitingOn,
  canRender,
  willMake,
  currentFrame,
  focusPrompt = false,
  missingMentions,
  selectedKfIndex,
  onSelectKf,
  onPromptDraft,
  onPromptSave,
  onRenameLabel,
  onChooseEdit,
  onSelectSlice,
  onMakeIndependent,
  onToggleSeam,
  onClearContinueFrom,
  onAddRef,
  onRemoveRef,
  onUpdateRefSelector,
  onSwapRefWithPicture,
  refSaving = false,
  onPinKeyframeImage,
  onUpdateKeyframeTime,
  onRemoveKeyframe,
  onJumpToShotFrame,
  onJumpToShot,
  onRenderShot,
  onHoverRender,
  onChooseFilm,
  onDeleteFilm,
  onDeleteClip,
  onDeleteShot,
  onClose,
}: ShotInspectorProps) {
  useSignal(store.names)
  const [editingLabel, setEditingLabel] = useState(false)
  const [labelDraft, setLabelDraft] = useState(shotDisplayLabel(shot))
  const [kfPickerOpen, setKfPickerOpen] = useState(false)
  const [kfAnchor, setKfAnchor] = useState<"first" | "mid" | "last">("first")
  const [kfPopoverStyle, setKfPopoverStyle] = useState<CSSProperties | null>(null)
  const kfBtnRef = useRef<HTMLButtonElement>(null)
  const kfPopoverRef = useRef<HTMLDivElement>(null)
  const kfFileInputRef = useRef<HTMLInputElement>(null)
  const editingShotIdRef = useRef<string | null>(null)

  useEffect(() => {
    editingShotIdRef.current = null
    setEditingLabel(false)
    setLabelDraft(shotDisplayLabel(shot))
    setKfPickerOpen(false)
  }, [shot.id])

  useLayoutEffect(() => {
    if (!kfPickerOpen) {
      setKfPopoverStyle(null)
      return
    }
    const updatePosition = () => {
      const btn = kfBtnRef.current
      if (!btn) return
      const rect = btn.getBoundingClientRect()
      const vw = window.innerWidth
      const vh = window.innerHeight
      const margin = 10
      const width = Math.min(312, vw - margin * 2)
      const left = Math.max(margin, Math.min(vw - width - margin, rect.left))
      const spaceAbove = rect.top - margin
      const spaceBelow = vh - rect.bottom - margin
      if (spaceAbove >= 220 || spaceAbove >= spaceBelow) {
        setKfPopoverStyle({
          position: "fixed",
          bottom: Math.round(vh - rect.top + 8),
          left: Math.round(left),
          width,
          maxHeight: Math.max(160, Math.floor(spaceAbove - 8)),
          zIndex: 100,
        })
      } else {
        setKfPopoverStyle({
          position: "fixed",
          top: Math.round(rect.bottom + 8),
          left: Math.round(left),
          width,
          maxHeight: Math.max(160, Math.floor(spaceBelow - 8)),
          zIndex: 100,
        })
      }
    }
    updatePosition()
    window.addEventListener("resize", updatePosition)
    window.addEventListener("scroll", updatePosition, true)
    return () => {
      window.removeEventListener("resize", updatePosition)
      window.removeEventListener("scroll", updatePosition, true)
    }
  }, [kfPickerOpen])

  useEffect(() => {
    if (!kfPickerOpen) return
    const onPointerDown = (e: globalThis.PointerEvent) => {
      const target = e.target as Node
      if (kfBtnRef.current?.contains(target) || kfPopoverRef.current?.contains(target)) return
      setKfPickerOpen(false)
    }
    const onKeyDown = (e: globalThis.KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault()
        e.stopPropagation()
        setKfPickerOpen(false)
      }
    }
    document.addEventListener("pointerdown", onPointerDown)
    document.addEventListener("keydown", onKeyDown)
    return () => {
      document.removeEventListener("pointerdown", onPointerDown)
      document.removeEventListener("keydown", onKeyDown)
    }
  }, [kfPickerOpen])

  const fps = rateOf(plan)
  const durationS = shot.frames / fps
  const isShort = shot.frames < MIN_RECOMMENDED_SHOT_FRAMES
  const colorIdx = shotColorIndex(plan, shot.id)
  const siblings = useMemo(() => clipsForShot(plan, shot.id), [plan, shot.id])
  const editSources = useMemo(() => (clip ? editSourcesUnder(plan, clip) : []), [plan, clip])
  const editLocked = useMemo(() => isEditShot(plan, shot.id), [plan, shot.id])
  const leadingSeam = useMemo(
    () => (clip ? adjoiningSeams(plan).find((s) => s.next.id === clip.id) ?? null : null),
    [plan, clip],
  )
  const prevShot = leadingSeam ? shotById(plan, leadingSeam.prev.shot_id) : undefined
  const continueSourceShot = !leadingSeam && shot.continue_from ? shotById(plan, shot.continue_from.shot_id) : undefined

  const blast = useMemo(() => downstreamShots(graph, shot.id), [graph, shot.id])
  const shotFilms = useMemo(() => filmsForShot(films, shot.id), [films, shot.id])
  const playingFilm = useMemo(() => playingFilmForShot(films, shot.id), [films, shot.id])

  const render = shotButton(plan, shot.id, willMake, films, [...blast.direct, ...blast.transitive])
  const renders = canRender && !render.refused
  // The shot's kind of edit, else its box's, where Cozy no longer has it (cl-1901).
  const tools = useSignal(store.tools)
  const savedEdit = shot.edit_mode ?? store.valueOf(assetName, "edit")
  const goneEdit = goneChoices(lookupTool(tools, "minimax-h3/edit", "video")?.fields ?? [], { edit: savedEdit })[0]

  const extraOptions = useMemo<ExtraMentionOption[]>(() => {
    const out: ExtraMentionOption[] = []
    for (const other of plan.shots) {
      if (shotNameKey(other.id) === shotNameKey(shot.id)) continue
      const label = shotDisplayLabel(other)
      const cIdx = shotColorIndex(plan, other.id)
      out.push({
        value: framePointToken(other.id, { by: "last" }),
        label: `${label} · last frame`,
        badge: "Frame",
        shotColor: cIdx,
      })
      out.push({
        value: framePointToken(other.id, { by: "seconds", at_s: 0 }),
        label: `${label} · 0:00.0`,
        badge: "Frame",
        shotColor: cIdx,
      })
      const otherClip = clipsForShot(plan, other.id).find(
        (c) => currentFrame >= c.at && currentFrame < c.at + (c.out - c.in),
      )
      if (otherClip) {
        const atS = Math.round(((otherClip.in + (currentFrame - otherClip.at)) / fps) * 10) / 10
        out.push({
          value: framePointToken(other.id, { by: "seconds", at_s: atS }),
          label: `${label} · playhead ${atS.toFixed(1)} s`,
          badge: "Frame",
          shotColor: cIdx,
        })
      }
    }
    return out
  }, [plan, shot.id, currentFrame, fps])

  const keyframes = shot.keyframes ?? []

  // Candidates for `+ Pin` keyframe into THIS shot: project images/characters + other acyclic shots
  const pictureCandidates = [...new Set(store.namesLike("", assetName).map((n) => baseOf(n)))]
    .filter((n) => n !== assetName)
    .map((n) => store.get(n))
    .filter(
      (rec): rec is NonNullable<typeof rec> =>
        Boolean(rec?.asset && (rec.asset.kind === "image" || rec.asset.fields?.character)),
    )
  const otherShots = plan.shots.filter((s) => shotNameKey(s.id) !== shotNameKey(shot.id))

  const anchorSeconds = (): number => {
    if (kfAnchor === "first") return shot.continue_from ? Number((1 / fps).toFixed(3)) : 0
    if (kfAnchor === "last") return Number(((shot.frames - 1) / fps).toFixed(3))
    return Number((shot.frames / 2 / fps).toFixed(3))
  }

  const handleUploadPicture = (ev: ChangeEvent<HTMLInputElement>) => {
    const file = ev.target.files?.[0]
    ev.target.value = ""
    if (!file) return
    const atS = anchorSeconds()
    setKfPickerOpen(false)
    store.ports.placeFiles(
      { name: file.name, aspect: 16 / 9, ready: Promise.resolve(file) },
      {
        saved: (savedName) => {
          onPinKeyframeImage(`<${savedName}>`, atS)
        },
      },
      assetName,
    )
  }

  const kfPopover =
    kfPickerOpen && kfPopoverStyle
      ? createPortal(
          <div
            ref={kfPopoverRef}
            className="pin-frame-popover kf-pin-popover canvas-control"
            role="dialog"
            aria-label={`Pin keyframe into ${shotDisplayLabel(shot)}`}
            style={kfPopoverStyle}
          >
            <div className="pin-frame-section">
              <div className="pin-frame-section-row">
                <span className="pin-frame-section-title">
                  Pin into {shotDisplayLabel(shot)}
                </span>
                <div className="pin-anchor-pills" role="group" aria-label="Keyframe position">
                  {(["first", "mid", "last"] as const).map((pos) => (
                    <button
                      key={pos}
                      type="button"
                      className={`pin-anchor-pill${kfAnchor === pos ? " active" : ""}`}
                      onClick={() => setKfAnchor(pos)}
                    >
                      {pos === "first" ? "Start" : pos === "mid" ? "Mid" : "End"}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="pin-frame-section">
              <div className="pin-frame-section-title">Project pictures</div>
              {pictureCandidates.length === 0 ? (
                <p className="pin-frame-empty">No pictures on the canvas yet.</p>
              ) : (
                <div className="pin-frame-targets">
                  {pictureCandidates.slice(0, 14).map((rec) => {
                    const file = shownOf(rec)
                    const atS = anchorSeconds()
                    return (
                      <button
                        key={`img:${rec.id}`}
                        type="button"
                        className="tb pin-target-btn"
                        onClick={() => {
                          onPinKeyframeImage(`<${rec.localName}>`, atS)
                          setKfPickerOpen(false)
                        }}
                      >
                        {file?.sha256 && (
                          <span className="ref-chip-thumb" aria-hidden>
                            <Thumb sha256={file.sha256} cardWidth={48} />
                          </span>
                        )}
                        <span>{rec.localName}</span>
                        <span className="pin-target-time">@ {formatDurationClean(atS)}</span>
                      </button>
                    )
                  })}
                </div>
              )}
              <button
                type="button"
                className="tb pin-upload-btn"
                onClick={() => kfFileInputRef.current?.click()}
              >
                Upload picture…
              </button>
            </div>

            {otherShots.length > 0 && (
              <div className="pin-frame-section">
                <div className="pin-frame-section-title">Frame from another shot</div>
                <div className="pin-frame-targets">
                  {otherShots.map((other) => {
                    const cycles = Boolean(wouldCreateCycle(plan, { fromShot: other.id, toShot: shot.id }))
                    const atS = anchorSeconds()
                    return (
                      <button
                        key={`shot:${other.id}`}
                        type="button"
                        className="tb pin-target-btn"
                        disabled={cycles}
                        title={
                          cycles
                            ? "Would create a dependency loop"
                            : `Pin last frame of ${shotDisplayLabel(other)} at ${formatDurationClean(atS)}`
                        }
                        onClick={() => {
                          onPinKeyframeImage(`<${framePointToken(other.id, { by: "last" })}>`, atS)
                          setKfPickerOpen(false)
                        }}
                      >
                        <span
                          className="ref-chip-dot"
                          style={{ background: `var(--shot-${shotColorIndex(plan, other.id)})` }}
                        />
                        <span>{shotDisplayLabel(other)} · last frame</span>
                        {cycles && <span className="pin-cycle-tag">Would loop</span>}
                      </button>
                    )
                  })}
                </div>
              </div>
            )}
          </div>,
          document.body,
        )
      : null

  return (
    <section className="shot-inspector canvas-control" aria-label={`Shot inspector for ${shotDisplayLabel(shot)}`}>
      <input
        ref={kfFileInputRef}
        type="file"
        accept="image/*"
        style={{ display: "none" }}
        onChange={handleUploadPicture}
      />
      <header className="shot-inspector-head">
        <div className="shot-inspector-title-group">
          <span
            className="shot-color-dot"
            style={{ background: `var(--shot-${colorIdx})` }}
            aria-hidden
          />
          {editingLabel ? (
            <input
              type="text"
              className="shot-label-input"
              aria-label="Shot label"
              value={labelDraft}
              autoFocus
              onChange={(e) => setLabelDraft(e.target.value)}
              onBlur={() => {
                const targetId = editingShotIdRef.current
                editingShotIdRef.current = null
                setEditingLabel(false)
                if (targetId === shot.id && labelDraft.trim()) onRenameLabel(labelDraft.trim())
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault()
                  const targetId = editingShotIdRef.current
                  editingShotIdRef.current = null
                  setEditingLabel(false)
                  if (targetId === shot.id && labelDraft.trim()) onRenameLabel(labelDraft.trim())
                } else if (e.key === "Escape") {
                  e.preventDefault()
                  e.stopPropagation()
                  editingShotIdRef.current = null
                  setEditingLabel(false)
                  setLabelDraft(shotDisplayLabel(shot))
                }
              }}
            />
          ) : (
            <button
              type="button"
              className="shot-label-btn"
              title="Click to rename shot"
              onClick={() => {
                editingShotIdRef.current = shot.id
                setLabelDraft(shotDisplayLabel(shot))
                setEditingLabel(true)
              }}
            >
              {shotDisplayLabel(shot)}
            </button>
          )}
          <span
            className={`shot-duration-pill${isShort ? " warn" : ""}`}
            title={isShort ? "5–15 s shots give the best motion" : undefined}
          >
            {formatDurationClean(durationS)}
          </span>

          {siblings.length > 1 && (
            <div className="shot-slices-bar">
              <span>Used in {siblings.length} places:</span>
              {siblings.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  className={`shot-slice-pill${clip && s.id === clip.id ? " active" : ""}`}
                  onClick={() => onSelectSlice(s.id)}
                >
                  {formatSliceRange(s, fps)}
                </button>
              ))}
              {clip && (
                <button
                  type="button"
                  className="tb shot-independent-btn"
                  onClick={() => onMakeIndependent(clip.id)}
                >
                  Make independent shot
                </button>
              )}
            </div>
          )}
        </div>

        <div className="shot-inspector-actions">
          <span className={`shot-status-pill status-${status}`}>
            {waitingOn.length > 0 ? (
              <button
                type="button"
                className="shot-wait-jump"
                onClick={() => onJumpToShot(waitingOn[0]!)}
              >
                Waiting on{" "}
                {waitingOn.length === 1
                  ? shotDisplayLabel(shotById(plan, waitingOn[0]!) ?? { id: waitingOn[0]!, frames: 1, prompt: "" })
                  : `${waitingOn.length} shots`}
              </button>
            ) : (
              statusTextOf(status)
            )}
          </span>

          {shotFilms.length > 0 && (
            <div className="shot-films-control" role="group" aria-label="Rendered shot films">
              {shotFilms.length > 1 && onChooseFilm ? (
                <select
                  className="shot-takes-select"
                  aria-label="Choose shot film"
                  value={playingFilm?.id ?? shotFilms[0]?.id ?? ""}
                  onChange={(e) => onChooseFilm(e.target.value)}
                >
                  {shotFilms.map((film) => {
                    const tooShort = film.frames < shot.frames
                    const tag = film.plays
                      ? film.suits
                        ? " · active"
                        : " · earlier words"
                      : tooShort
                        ? " · shorter"
                        : ""
                    return (
                      <option key={film.id} value={film.id} disabled={tooShort}>
                        Film #{film.number} ({formatDurationClean(film.frames / fps)}){tag}
                      </option>
                    )
                  })}
                </select>
              ) : (
                <span className="shot-film-num">Film #{shotFilms[0]!.number}</span>
              )}
              {onDeleteFilm && (playingFilm ?? shotFilms[0]) && (
                <button
                  type="button"
                  className="tb shot-film-del-btn"
                  title="Delete this shot film (undoable)"
                  onClick={() => onDeleteFilm((playingFilm ?? shotFilms[0])!.id)}
                >
                  Delete film
                </button>
              )}
            </div>
          )}

          <button
            type="button"
            className="tb primary shot-render-btn"
            disabled={!renders}
            title={render.title}
            onMouseEnter={() => onHoverRender(true)}
            onMouseLeave={() => onHoverRender(false)}
            onClick={() => onRenderShot(shot.id, render.makes)}
          >
            {playingFilm ? "↻" : "▶"} {render.label}
          </button>

          {(clip || onDeleteShot) && (
            <button
              type="button"
              className="tb shot-delete-btn"
              title={clip ? "Remove clip (Delete)" : "Remove shot"}
              onClick={() => (clip ? onDeleteClip(clip.id) : onDeleteShot?.(shot.id))}
            >
              Remove
            </button>
          )}

          <button
            type="button"
            className="iconb"
            aria-label="Close shot inspector"
            title="Close inspector (Esc)"
            onClick={onClose}
          >
            ×
          </button>
        </div>
      </header>

      {(leadingSeam || continueSourceShot || editSources.length > 0) && (
        <div className="shot-seam-strip">
          {leadingSeam && prevShot && (() => {
            const startKf = startKeyframeOf(plan, shot.id)
            return (
              <div className="shot-seam-toggle" role="group" aria-label="Leading seam continuity">
                <span className="shot-strip-label">Seam:</span>
                <button
                  type="button"
                  className={`seam-seg${!leadingSeam.continuous ? " active" : ""}`}
                  aria-pressed={!leadingSeam.continuous}
                  onClick={() => {
                    if (leadingSeam.continuous) onToggleSeam(leadingSeam.prev.id, leadingSeam.next.id)
                  }}
                >
                  | Hard Cut
                </button>
                <button
                  type="button"
                  className={`seam-seg${leadingSeam.continuous ? " active continuous" : ""}`}
                  aria-pressed={leadingSeam.continuous}
                  disabled={editSources.length > 0}
                  title={
                    editSources.length > 0
                      ? "Continue motion cannot be used on an Edit Source shot"
                      : startKf && !leadingSeam.continuous
                        ? `Continue motion from ${shotDisplayLabel(prevShot)} — drops picture pinned at 0:00 (${startKf.image})`
                        : `Continue motion from ${shotDisplayLabel(prevShot)}`
                  }
                  onClick={() => {
                    if (!leadingSeam.continuous) onToggleSeam(leadingSeam.prev.id, leadingSeam.next.id)
                  }}
                >
                  Continue from {shotDisplayLabel(prevShot)} →
                </button>
                {startKf && !leadingSeam.continuous && editSources.length === 0 && (
                  <span className="shot-seam-warn" role="note">
                    Switching to Continue drops the picture pinned at 0:00.
                  </span>
                )}
              </div>
            )
          })()}
          {!leadingSeam && continueSourceShot && onClearContinueFrom && (
            <div className="shot-seam-toggle" role="group" aria-label="Motion continuity">
              <span className="shot-strip-label">Motion:</span>
              <button
                type="button"
                className="seam-seg"
                aria-pressed={false}
                onClick={() => onClearContinueFrom(shot.id)}
              >
                | Hard Cut
              </button>
              <button
                type="button"
                className="seam-seg active continuous"
                aria-pressed={true}
                onClick={() => onJumpToShot(continueSourceShot.id)}
              >
                Continue from {shotDisplayLabel(continueSourceShot)} →
              </button>
            </div>
          )}
          {editSources.length > 0 && (
            <div className="shot-edit-lock">
              <span className="shot-strip-label">Edit Source:</span>
              {editSources.map((es) => (
                <span key={es.id} className="shot-edit-badge">
                  {es.source_mention || es.id} · {formatDurationClean(es.in / fps)}–{formatDurationClean(es.out / fps)}
                </span>
              ))}
            </div>
          )}
          {editSources.length > 0 && goneEdit && <GoneChoice field={goneEdit} was={savedEdit} onChoose={(kind) => onChooseEdit(kind as ShotEditMode)} />}
        </div>
      )}

      <div className="shot-script-box">
        <div className="shot-script-head">
          <span className="shot-strip-label">Script</span>
          <span className="shot-script-hint">Type &lt; to mention assets or shot frames</span>
        </div>
        <div key={shot.id} className="shot-script-editor">
          <MentionText
            key={shot.id}
            asset={assetName}
            place={`video-shot:${shot.id}`}
            value={shot.prompt}
            label={`${shotDisplayLabel(shot)} script`}
            placeholder="Describe this shot (camera, subject, lighting, action, sound)…"
            missing={missingMentions}
            thumbs={false}
            focus={focusPrompt}
            extraOptions={extraOptions}
            onChipClick={(mention) => {
              const parsed = parseShotFrameRef(plan, mention)
              if (parsed) onJumpToShotFrame(parsed.shot.id, parsed.selector)
            }}
            onSubmit={renders ? () => onRenderShot(shot.id, render.makes) : undefined}
            onDraft={onPromptDraft}
            onSave={onPromptSave}
          />
        </div>
      </div>

      <ReferenceTray
        plan={plan}
        shot={shot}
        films={films}
        shotStatus={status}
        refSaving={refSaving}
        assetName={assetName}
        store={store}
        onAddRef={onAddRef}
        onRemoveRef={onRemoveRef}
        onUpdateRefSelector={onUpdateRefSelector}
        onSwapRefWithPicture={onSwapRefWithPicture}
        onJumpToShotFrame={onJumpToShotFrame}
      />

      <div className="shot-kf-strip">
        <span className="shot-strip-label">
          Keyframes ({keyframes.length}/{MAX_KEYFRAMES_PER_SHOT})
        </span>
        <div className="shot-kf-list">
          {keyframes.map((kf, idx) => {
            const seg = parseShotFrameRef(plan, kf.image)
            const inner = kf.image.trim().replace(/^<|>$/g, "")
            const fp = framePointOf(inner)
            const file = !seg && !fp ? store.fileOf(inner, assetName) : null
            const isFirst = Math.round(kf.at_s * fps) === 0
            const isLast = Math.round(kf.at_s * fps) >= shot.frames - 1
            const sourceLabel = seg
              ? `${shotDisplayLabel(seg.shot)} · ${formatFramePoint(seg.selector)}`
              : fp
                ? `${stripRolePrefix(fp.base)} · ${formatFramePoint(fp.selector)}`
                : baseOf(inner)
            const frameBadge = seg ? formatFramePoint(seg.selector) : fp ? formatFramePoint(fp.selector) : "KF"
            return (
              <div
                key={`${kf.image}:${idx}`}
                className={`shot-kf-chip${selectedKfIndex === idx ? " selected" : ""}`}
                onClick={() => onSelectKf(idx)}
              >
                <span className="ref-chip-thumb" aria-hidden>
                  {file?.sha256 ? (
                    <Thumb sha256={file.sha256} cardWidth={48} />
                  ) : (
                    <span
                      className="kf-thumb-fallback"
                      style={
                        seg ? { borderBottom: `2px solid var(--shot-${shotColorIndex(plan, seg.shot.id)})` } : undefined
                      }
                    >
                      {frameBadge}
                    </span>
                  )}
                </span>
                <input
                  type="number"
                  className="shot-kf-time-input"
                  aria-label={`Keyframe ${idx + 1} timestamp in seconds`}
                  min={shot.continue_from ? Number((1 / fps).toFixed(2)) : 0}
                  max={Number(((shot.frames - 1) / fps).toFixed(2))}
                  step={0.1}
                  value={Number(kf.at_s.toFixed(2))}
                  onChange={(e) => {
                    const n = Number(e.target.value)
                    if (Number.isFinite(n)) onUpdateKeyframeTime(idx, n)
                  }}
                />
                <span className="shot-kf-role">{isFirst ? "Start" : isLast ? "End" : "s"}</span>
                <span className="shot-kf-src" title={kf.image}>
                  {sourceLabel}
                </span>
                <button
                  type="button"
                  className="ref-chip-remove"
                  aria-label={`Remove keyframe ${idx + 1}`}
                  onClick={(e) => {
                    e.stopPropagation()
                    onRemoveKeyframe(idx)
                  }}
                >
                  ×
                </button>
              </div>
            )
          })}
          {keyframes.length < MAX_KEYFRAMES_PER_SHOT && !editLocked && (
            <button
              ref={kfBtnRef}
              type="button"
              className="tb shot-kf-add"
              aria-expanded={kfPickerOpen}
              onClick={() => setKfPickerOpen((o) => !o)}
            >
              + Pin
            </button>
          )}
        </div>
      </div>
      {kfPopover}
    </section>
  )
}

import { useEffect, useMemo, useRef, useState } from "react"
import type { CanvasStore } from "../CanvasStore"
import { MentionText, type ExtraMentionOption } from "../MentionText"
import { baseOf, formatFramePoint, framePointOf, framePointToken, stripRolePrefix } from "../ranges"
import { Thumb } from "../Media"
import { ReferenceTray } from "./ReferenceTray"
import { downstreamShots, type DependencyGraph } from "./timelineGraph"
import {
  adjoiningSeams,
  allShotTakes,
  clipsForShot,
  editSourcesUnder,
  isEditShot,
  MAX_KEYFRAMES_PER_SHOT,
  MIN_RECOMMENDED_SHOT_FRAMES,
  parseShotFrameRef,
  rateOf,
  shotById,
  shotColorIndex,
  shotDisplayLabel,
  shotNameKey,
  type FrameSelector,
  type Shot,
  type ShotBuildStatus,
  type ShotRef,
  type TimelineClip,
  type VideoPlanV2,
} from "./videoPlan"

export interface ShotInspectorProps {
  readonly plan: VideoPlanV2
  readonly shot: Shot
  readonly clip?: TimelineClip | null
  readonly assetName: string
  readonly store: CanvasStore
  readonly graph: DependencyGraph
  readonly status: ShotBuildStatus
  readonly waitingOn: readonly string[]
  readonly canRender: boolean
  readonly currentFrame: number
  readonly focusPrompt?: boolean
  readonly missingMentions: string[]
  readonly selectedKfIndex: number | null
  readonly onSelectKf: (index: number | null) => void
  readonly onPromptDraft: (prompt: string) => void
  readonly onPromptSave: () => void
  readonly onRenameLabel: (label: string) => void
  readonly onSelectSlice: (clipId: string) => void
  readonly onMakeIndependent: (clipId: string) => void
  readonly onToggleSeam: (prevClipId: string, nextClipId: string) => void
  readonly onClearContinueFrom?: (shotId: string) => void
  readonly onAddRef: (ref: ShotRef) => void
  readonly onRemoveRef: (index: number) => void
  readonly onPinKeyframePrompt: () => void
  readonly onUpdateKeyframeTime: (index: number, atS: number) => void
  readonly onRemoveKeyframe: (index: number) => void
  readonly onJumpToShotFrame: (shotId: string, selector: FrameSelector) => void
  readonly onJumpToShot: (shotId: string) => void
  readonly onRenderShot: (shotId: string) => void
  readonly onHoverRender: (hovering: boolean) => void
  readonly onSelectTake?: (shotId: string, takeId: string) => void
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

/**
 * Per-Shot Exact Payload Inspector (`cl-1847` §3.1):
 * Shows the exact verbatim MiniMax-H3 script, Reference Tray, seam Hard Cut vs Continue toggle,
 * split-slice indicators + Make independent shot, cr-757 Keyframes strip, per-shot takes, and
 * single-shot Regenerate with downstream blast-radius hover highlight.
 */
export function ShotInspector({
  plan,
  shot,
  clip,
  assetName,
  store,
  graph,
  status,
  waitingOn,
  canRender,
  currentFrame,
  focusPrompt = false,
  missingMentions,
  selectedKfIndex,
  onSelectKf,
  onPromptDraft,
  onPromptSave,
  onRenameLabel,
  onSelectSlice,
  onMakeIndependent,
  onToggleSeam,
  onClearContinueFrom,
  onAddRef,
  onRemoveRef,
  onPinKeyframePrompt,
  onUpdateKeyframeTime,
  onRemoveKeyframe,
  onJumpToShotFrame,
  onJumpToShot,
  onRenderShot,
  onHoverRender,
  onSelectTake,
  onDeleteClip,
  onDeleteShot,
  onClose,
}: ShotInspectorProps) {
  const [editingLabel, setEditingLabel] = useState(false)
  const [labelDraft, setLabelDraft] = useState(shotDisplayLabel(shot))
  const editingShotIdRef = useRef<string | null>(null)
  useEffect(() => {
    editingShotIdRef.current = null
    setEditingLabel(false)
    setLabelDraft(shotDisplayLabel(shot))
  }, [shot.id])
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
  const blastList = useMemo(() => {
    const all = [...blast.direct, ...blast.transitive]
    return all.map((id) => shotDisplayLabel(shotById(plan, id) ?? { id, frames: 1, prompt: "" }))
  }, [blast, plan])

  const renderTooltip = blastList.length
    ? `Re-renders ${shotDisplayLabel(shot)}; ${blastList.join(", ")} will be marked stale.`
    : `Re-renders ${shotDisplayLabel(shot)} only (isolated by Hard Cut).`

  // Extra `<segN:t>` autocomplete options for MentionText so users can type `<seg` cleanly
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
          label: `${label} · playhead ${atS.toFixed(1)}s`,
          badge: "Frame",
          shotColor: cIdx,
        })
      }
    }
    return out
  }, [plan, shot.id, currentFrame, fps])

  const takes = useMemo(() => allShotTakes(shot), [shot])
  const keyframes = shot.keyframes ?? []

  return (
    <section className="shot-inspector canvas-control" aria-label={`Shot inspector for ${shotDisplayLabel(shot)}`}>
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
          <span className={`shot-duration-pill${isShort ? " warn" : ""}`} title={isShort ? "MiniMax-H3 recommends 5–15 s shots" : undefined}>
            {durationS.toFixed(1)}s ({shot.frames}f)
          </span>
          <span className="shot-id-code">
            <code>{shot.id}</code>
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
                Waiting on {waitingOn.length === 1 ? shotDisplayLabel(shotById(plan, waitingOn[0]!) ?? { id: waitingOn[0]!, frames: 1, prompt: "" }) : `${waitingOn.length} shots`}
              </button>
            ) : (
              status.charAt(0).toUpperCase() + status.slice(1)
            )}
          </span>

          {takes.length > 1 && onSelectTake && (
            <select
              className="shot-takes-select"
              aria-label="Shot takes"
              value={shot.take?.take_id ?? takes[0]?.take_id ?? ""}
              onChange={(e) => onSelectTake(shot.id, e.target.value)}
            >
              {takes.map((t, i) => (
                <option key={t.take_id} value={t.take_id}>
                  Take {takes.length - i}
                </option>
              ))}
            </select>
          )}

          <button
            type="button"
            className="tb primary shot-render-btn"
            disabled={!canRender || !shot.prompt.trim()}
            title={renderTooltip}
            onMouseEnter={() => onHoverRender(true)}
            onMouseLeave={() => onHoverRender(false)}
            onClick={() => onRenderShot(shot.id)}
          >
            {shot.take ? "↻ Regenerate shot" : "▶ Render shot"}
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
          {leadingSeam && prevShot && (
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
                    : `Continue motion from ${shotDisplayLabel(prevShot)}`
                }
                onClick={() => {
                  if (!leadingSeam.continuous) onToggleSeam(leadingSeam.prev.id, leadingSeam.next.id)
                }}
              >
                Continue from {shotDisplayLabel(prevShot)} →
              </button>
            </div>
          )}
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
                  {es.source_mention || es.id} · {(es.in / fps).toFixed(1)}s–{(es.out / fps).toFixed(1)}s
                </span>
              ))}
            </div>
          )}
        </div>
      )}

      <div className="shot-script-box">
        <div className="shot-script-head">
          <span className="shot-strip-label">Exact MiniMax-H3 Script (sent verbatim)</span>
          <span className="shot-script-hint">Type &lt; for assets or &lt;segN:t&gt; frame refs</span>
        </div>
        <div key={shot.id} className="shot-script-editor">
          <MentionText
            key={shot.id}
            asset={assetName}
            place={`video-shot:${shot.id}`}
            value={shot.prompt}
            label={`${shotDisplayLabel(shot)} script`}
            placeholder="Describe this shot verbatim ([0:00] camera, subject, lighting, action, audio)…"
            missing={missingMentions}
            thumbs={false}
            focus={focusPrompt}
            extraOptions={extraOptions}
            onChipClick={(mention) => {
              const parsed = parseShotFrameRef(plan, mention)
              if (parsed) onJumpToShotFrame(parsed.shot.id, parsed.selector)
            }}
            onSubmit={canRender && shot.prompt.trim() ? () => onRenderShot(shot.id) : undefined}
            onDraft={onPromptDraft}
            onSave={onPromptSave}
          />
        </div>
      </div>

      <ReferenceTray
        plan={plan}
        shot={shot}
        assetName={assetName}
        store={store}
        onAddRef={onAddRef}
        onRemoveRef={onRemoveRef}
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
                <span className="shot-kf-role">{isFirst ? "First" : isLast ? "Last" : "s"}</span>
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
            <button type="button" className="tb shot-kf-add" onClick={onPinKeyframePrompt}>
              + Pin
            </button>
          )}
        </div>
      </div>
    </section>
  )
}

import { type CSSProperties, type DragEvent, useState } from "react"
import { useSignal } from "../../ui/signal"
import type { CanvasStore } from "../CanvasStore"
import { Thumb } from "../Media"
import { baseOf, formatFramePoint, framePointOf } from "../ranges"
import { shownOf } from "../shown"
import { frameRefThumbUrl } from "./directorClient"
import { DRAG_FRAME_MIME, type DraggedTimelineFrame } from "./PinFrameMenu"
import { wouldCreateCycle } from "./timelineGraph"
import {
  parseShotFrameRef,
  shotById,
  shotColorIndex,
  shotDisplayLabel,
  shotNameKey,
  type FrameSelector,
  type Shot,
  type ShotRef,
  type VideoPlanV2,
} from "./videoPlan"

export interface ReferenceTrayProps {
  readonly plan: VideoPlanV2
  readonly shot: Shot
  readonly assetName: string
  readonly store: CanvasStore
  readonly onAddRef: (ref: ShotRef) => void
  readonly onRemoveRef: (index: number) => void
  readonly onJumpToShotFrame: (shotId: string, selector: FrameSelector) => void
}

interface ResolvedChip {
  readonly badge: "Char" | "Img" | "Ref" | "Frame" | "Anchor" | "Audio"
  readonly label: string
  readonly sha256?: string
  readonly thumbUrl?: string
  readonly shotColor?: number
  readonly jump?: { readonly shotId: string; readonly selector: FrameSelector }
}

function resolveRefChip(plan: VideoPlanV2, assetName: string, store: CanvasStore, ref: ShotRef): ResolvedChip {
  if (ref.kind === "shot_frame") {
    const target = shotById(plan, ref.shot_id)
    const targetLabel = target ? shotDisplayLabel(target) : ref.shot_id
    return {
      badge: ref.subject ? "Anchor" : "Frame",
      label: ref.label || `${targetLabel} · ${formatFramePoint(ref.selector)}`,
      thumbUrl: frameRefThumbUrl(store.projectId, assetName, ref.shot_id, ref.selector, 120) ?? undefined,
      shotColor: target ? shotColorIndex(plan, target.id) : 0,
      jump: { shotId: target?.id ?? ref.shot_id, selector: ref.selector },
    }
  }
  if (ref.kind === "digest") {
    return {
      badge: ref.media === "audio" ? "Audio" : ref.media === "video" ? "Ref" : "Img",
      label: ref.label || `${ref.media} ref`,
      sha256: ref.sha256,
    }
  }
  const inner = ref.mention.trim().replace(/^<|>$/g, "")
  const seg = parseShotFrameRef(plan, ref.mention)
  if (seg) {
    return {
      badge: "Frame",
      label: ref.label || `${shotDisplayLabel(seg.shot)} · ${formatFramePoint(seg.selector)}`,
      thumbUrl: frameRefThumbUrl(store.projectId, assetName, seg.shot.id, seg.selector, 120) ?? undefined,
      shotColor: shotColorIndex(plan, seg.shot.id),
      jump: { shotId: seg.shot.id, selector: seg.selector },
    }
  }
  const fp = framePointOf(inner)
  if (fp) {
    return {
      badge: "Frame",
      label: ref.label || `${fp.base} · ${formatFramePoint(fp.selector)}`,
      thumbUrl: frameRefThumbUrl(store.projectId, assetName, fp.base, fp.selector, 120) ?? undefined,
    }
  }
  const nodeName = baseOf(inner)
  const rec = store.get(nodeName)
  const file = store.fileOf(inner, assetName) ?? (rec ? shownOf(rec) : null)
  const isChar = Boolean(rec?.asset?.fields?.character)
  const kind = rec?.asset?.kind ?? file?.field
  const badge: ResolvedChip["badge"] = isChar
    ? "Char"
    : kind === "video"
      ? "Ref"
      : kind === "audio"
        ? "Audio"
        : "Img"
  return {
    badge,
    label: ref.label || nodeName,
    sha256: file?.sha256,
  }
}

/**
 * Per-Shot Reference Tray for non-time-aligned inputs (`<Character>`, `<Image>`, loose `<Video>` Ref2VA,
 * `<segN:t>` cross-segment frame refs, and Phase 4 subject anchors). Never masquerades as a lower track.
 */
export function ReferenceTray({
  plan,
  shot,
  assetName,
  store,
  onAddRef,
  onRemoveRef,
  onJumpToShotFrame,
}: ReferenceTrayProps) {
  const [pickerOpen, setPickerOpen] = useState(false)
  const [dropActive, setDropActive] = useState(false)
  useSignal(store.names)
  const refs = shot.refs ?? []

  const canvasCandidates = [...new Set(store.namesLike("", assetName).map((n) => baseOf(n)))]
    .filter((name) => name !== assetName)
    .map((name) => store.get(name))
    .filter((rec): rec is NonNullable<typeof rec> => Boolean(rec?.asset && rec.asset.kind !== "text"))

  const otherShots = plan.shots.filter((s) => shotNameKey(s.id) !== shotNameKey(shot.id))

  const handleDragOver = (e: DragEvent<HTMLDivElement>) => {
    if (e.dataTransfer.types.includes(DRAG_FRAME_MIME)) {
      e.preventDefault()
      e.dataTransfer.dropEffect = "copy"
      setDropActive(true)
    }
  }

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    setDropActive(false)
    const raw = e.dataTransfer.getData(DRAG_FRAME_MIME)
    if (!raw) return
    e.preventDefault()
    e.stopPropagation()
    try {
      const parsed = JSON.parse(raw) as DraggedTimelineFrame
      if (parsed.shotId) {
        if (shotNameKey(parsed.shotId) === shotNameKey(shot.id)) return
        if (wouldCreateCycle(plan, { fromShot: parsed.shotId, toShot: shot.id })) return
        onAddRef({
          kind: "shot_frame",
          shot_id: parsed.shotId,
          selector: parsed.selector,
        })
      } else if (parsed.token) {
        onAddRef({ kind: "mention", mention: parsed.token })
      }
    } catch {
      // Ignore malformed drop payload
    }
  }

  return (
    <div
      className={`ref-tray${dropActive ? " drop-active" : ""}`}
      onDragOver={handleDragOver}
      onDragLeave={() => setDropActive(false)}
      onDrop={handleDrop}
    >
      <span className="ref-tray-label">Reference Tray</span>
      <div className="ref-tray-chips">
        {refs.length === 0 && (
          <span className="ref-tray-empty">Drop &lt;Character&gt;, &lt;Image&gt;, loose &lt;Video&gt;, or scrub-pinned &lt;segN:t&gt; frame</span>
        )}
        {refs.map((ref, idx) => {
          const chip = resolveRefChip(plan, assetName, store, ref)
          return (
            <span
              key={`${idx}:${chip.label}`}
              className={`ref-chip ref-chip-${chip.badge.toLowerCase()}`}
              style={
                chip.shotColor !== undefined
                  ? ({ "--chip-shot-color": `var(--shot-${chip.shotColor})` } as CSSProperties)
                  : undefined
              }
            >
              <button
                type="button"
                className="ref-chip-body"
                title={chip.jump ? `Jump playhead to ${chip.label}` : chip.label}
                onClick={() => {
                  if (chip.jump) onJumpToShotFrame(chip.jump.shotId, chip.jump.selector)
                }}
              >
                {chip.shotColor !== undefined && <span className="ref-chip-dot" aria-hidden />}
                {(chip.sha256 || chip.thumbUrl) && (
                  <span className="ref-chip-thumb" aria-hidden>
                    {chip.sha256 ? <Thumb sha256={chip.sha256} cardWidth={48} /> : <img src={chip.thumbUrl} alt="" loading="lazy" />}
                  </span>
                )}
                <span className="ref-chip-name">{chip.label}</span>
                <span className="ref-chip-badge">{chip.badge}</span>
              </button>
              <button
                type="button"
                className="ref-chip-remove"
                aria-label={`Remove ${chip.label}`}
                title={`Remove ${chip.label}`}
                onClick={() => onRemoveRef(idx)}
              >
                ×
              </button>
            </span>
          )
        })}

        <div className="ref-tray-add-wrap">
          <button
            type="button"
            className="tb ref-tray-add"
            aria-expanded={pickerOpen}
            onClick={() => setPickerOpen((open) => !open)}
          >
            + Add ref
          </button>
          {pickerOpen && (
            <div className="ref-picker-popover canvas-control" role="menu" aria-label="Add reference">
              {otherShots.length > 0 && (
                <div className="ref-picker-group">
                  <div className="ref-picker-heading">Other shots (&lt;segN:last&gt;)</div>
                  {otherShots.map((other) => {
                    const cycles = Boolean(wouldCreateCycle(plan, { fromShot: other.id, toShot: shot.id }))
                    return (
                      <button
                        key={other.id}
                        type="button"
                        role="menuitem"
                        className="ref-picker-item"
                        disabled={cycles}
                        title={cycles ? "Would create cycle" : `Use last frame of ${shotDisplayLabel(other)}`}
                        onClick={() => {
                          onAddRef({ kind: "shot_frame", shot_id: other.id, selector: { by: "last" } })
                          setPickerOpen(false)
                        }}
                      >
                        <span
                          className="ref-chip-dot"
                          style={{ background: `var(--shot-${shotColorIndex(plan, other.id)})` }}
                        />
                        <span>{shotDisplayLabel(other)} · last frame</span>
                        {cycles && <span className="ref-picker-hint">Would create cycle</span>}
                      </button>
                    )
                  })}
                </div>
              )}
              {canvasCandidates.length > 0 && (
                <div className="ref-picker-group">
                  <div className="ref-picker-heading">Project assets</div>
                  {canvasCandidates.slice(0, 12).map((rec) => {
                    const kind = rec.asset?.fields?.character ? "Char" : rec.asset?.kind === "video" ? "Ref" : rec.asset?.kind === "audio" ? "Audio" : "Img"
                    return (
                      <button
                        key={rec.id}
                        type="button"
                        role="menuitem"
                        className="ref-picker-item"
                        onClick={() => {
                          onAddRef({ kind: "mention", mention: `<${rec.localName}>` })
                          setPickerOpen(false)
                        }}
                      >
                        <span>{rec.localName}</span>
                        <span className="ref-chip-badge">{kind}</span>
                      </button>
                    )
                  })}
                </div>
              )}
              {otherShots.length === 0 && canvasCandidates.length === 0 && (
                <p className="ref-picker-empty">No other shots or media assets in this project yet.</p>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

import {
  type ChangeEvent,
  type CSSProperties,
  type DragEvent,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react"
import { createPortal } from "react-dom"
import type { ShotFilm } from "../../api/calcifer"
import { useConnection } from "../../app/Connection"
import { mediaEpoch } from "../../app/media"
import { useSignal } from "../../ui/signal"
import type { CanvasStore, NodeRecord } from "../CanvasStore"
import { Thumb } from "../Media"
import { baseOf, formatFramePoint, framePointOf, stripRolePrefix } from "../ranges"
import { shownOf } from "../shown"
import { DRAG_FRAME_MIME, type DraggedTimelineFrame } from "./PinFrameMenu"
import { wouldCreateCycle } from "./timelineGraph"
import {
  clipsForShot,
  filmsForShot,
  formatDurationClean,
  maxKeyframeSeconds,
  parseShotFrameRef,
  playingFilmForShot,
  rateOf,
  resolveSelectorFrame,
  shotById,
  shotColorIndex,
  shotDisplayLabel,
  shotNameKey,
  shotRefPictureVersion,
  type FrameSelector,
  type Shot,
  type ShotBuildStatus,
  type ShotRef,
  type VideoPlanV2,
} from "./videoPlan"

export interface ReferenceTrayProps {
  readonly plan: VideoPlanV2
  readonly shot: Shot
  readonly films: readonly ShotFilm[]
  readonly shotStatus?: ShotBuildStatus
  readonly refSaving?: boolean
  readonly assetName: string
  readonly store: CanvasStore
  readonly onAddRef: (ref: ShotRef) => void
  readonly onRemoveRef: (index: number) => void
  readonly onUpdateRefSelector: (ref: ShotRef, selector: FrameSelector) => void
  readonly onSwapRefWithPicture: (ref: ShotRef, pictureMention: string) => void
  readonly onJumpToShotFrame: (shotId: string, selector: FrameSelector) => void
}

interface ResolvedChip {
  readonly badge: "Char" | "Img" | "Ref" | "Frame" | "From shot" | "Audio"
  readonly badgeClass: string
  readonly label: string
  readonly sha256?: string
  readonly shotColor?: number
  readonly shotFrame?: { readonly shotId: string; readonly selector: FrameSelector; readonly isCutout: boolean }
}

const POPOVER_WIDTH = 316

/** Whom H3 gets no picture of, though the frame they'd be in is shown. */
const NOT_CUT: Record<string, { readonly badge: string; readonly why: string }> = {
  unsought: { badge: "Not cut out yet", why: "This is the whole frame. They're cut out of it when this shot is rendered." },
  unfound: { badge: "Not found", why: "They weren't found in that shot, so H3 gets no picture of them." },
}

function resolveRefChip(plan: VideoPlanV2, assetName: string, store: CanvasStore, ref: ShotRef): ResolvedChip {
  if (ref.kind === "shot_frame") {
    const target = shotById(plan, ref.shot_id)
    const targetLabel = target ? shotDisplayLabel(target) : ref.shot_id
    const isCutout = Boolean(ref.subject?.trim())
    return {
      badge: isCutout ? "From shot" : "Frame",
      badgeClass: isCutout ? "anchor" : "frame",
      label: ref.label || `${targetLabel} · ${formatFramePoint(ref.selector)}`,
      shotColor: target ? shotColorIndex(plan, target.id) : 0,
      shotFrame: { shotId: target?.id ?? ref.shot_id, selector: ref.selector, isCutout },
    }
  }
  if (ref.kind === "digest") {
    const badge = ref.media === "audio" ? "Audio" : ref.media === "video" ? "Ref" : "Img"
    return {
      badge,
      badgeClass: badge.toLowerCase(),
      label: ref.label || `${ref.media} ref`,
      sha256: ref.sha256,
    }
  }
  const inner = ref.mention.trim().replace(/^<|>$/g, "")
  const seg = parseShotFrameRef(plan, ref.mention)
  if (seg) {
    return {
      badge: "Frame",
      badgeClass: "frame",
      label: ref.label || `${shotDisplayLabel(seg.shot)} · ${formatFramePoint(seg.selector)}`,
      shotColor: shotColorIndex(plan, seg.shot.id),
      shotFrame: { shotId: seg.shot.id, selector: seg.selector, isCutout: false },
    }
  }
  const fp = framePointOf(inner)
  if (fp) {
    return {
      badge: "Frame",
      badgeClass: "frame",
      label: ref.label || `${stripRolePrefix(fp.base)} · ${formatFramePoint(fp.selector)}`,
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
    badgeClass: badge.toLowerCase(),
    label: ref.label || nodeName,
    sha256: file?.sha256,
  }
}

/**
 * Fetches one shot-reference picture from Calcifer via the project transport (vault-safe, revokes blob URLs
 * immediately on lock/sign-out/unmount, and falls back silently on 404/decode errors with zero retry spam).
 */
function useRefPicture(
  projectId: string | null,
  url: string | undefined,
  paused: boolean,
): { readonly src?: string; readonly shows?: string; readonly onError: () => void } {
  const { client, bridge, privateViewEpoch, signedOut } = useConnection()
  const [shown, setShown] = useState<{ readonly url: string; readonly src: string; readonly shows?: string } | null>(null)
  const [failedUrl, setFailedUrl] = useState<string | null>(null)
  const blobRef = useRef<string | null>(null)

  useEffect(() => {
    return () => {
      if (blobRef.current) {
        URL.revokeObjectURL(blobRef.current)
        blobRef.current = null
      }
    }
  }, [])

  useEffect(() => {
    const clearBlob = () => {
      if (blobRef.current) {
        URL.revokeObjectURL(blobRef.current)
        blobRef.current = null
      }
      setShown(null)
    }
    if (!projectId || !url) {
      clearBlob()
      setFailedUrl(null)
      return
    }
    if (paused) return
    let active = true
    const controller = new AbortController()
    const epoch = mediaEpoch(projectId)
    const projectEpoch = bridge.projectEpoch(projectId)
    const current = () =>
      active &&
      !signedOut.get() &&
      mediaEpoch(projectId) === epoch &&
      bridge.projectEpoch(projectId) === projectEpoch

    const stop = () => {
      active = false
      controller.abort()
      clearBlob()
    }
    const unwatch = privateViewEpoch.subscribe(() => {
      if (bridge.projectEpoch(projectId) !== projectEpoch) stop()
    })
    const unsign = signedOut.subscribe(() => {
      if (signedOut.get()) stop()
    })

    void (async () => {
      try {
        const response = await client.transport.fetch(url, { signal: controller.signal, cache: "no-store" })
        if (!current()) {
          void response.body?.cancel()
          return
        }
        if (!response.ok) {
          void response.body?.cancel()
          clearBlob()
          setFailedUrl(url)
          return
        }
        const blob = await response.blob()
        if (!current()) return
        const nextBlobUrl = URL.createObjectURL(blob)
        if (blobRef.current) URL.revokeObjectURL(blobRef.current)
        blobRef.current = nextBlobUrl
        setFailedUrl(null)
        setShown({ url, src: nextBlobUrl, shows: response.headers.get("cozy-picture") ?? undefined })
      } catch {
        if (!current()) return
        clearBlob()
        setFailedUrl(url)
      }
    })()

    return () => {
      active = false
      controller.abort()
      unwatch()
      unsign()
    }
  }, [client, bridge, privateViewEpoch, signedOut, projectId, url, paused])

  return {
    ...(shown && failedUrl !== url ? { src: shown.src, shows: shown.shows } : {}),
    onError: () => {
      if (url) setFailedUrl(url)
      setShown(null)
    },
  }
}

interface ShotFrameChipProps {
  readonly plan: VideoPlanV2
  readonly shot: Shot
  readonly refItem: ShotRef
  readonly index: number
  readonly chip: ResolvedChip & { readonly shotFrame: NonNullable<ResolvedChip["shotFrame"]> }
  readonly films: readonly ShotFilm[]
  readonly shotStatus?: ShotBuildStatus
  readonly refSaving: boolean
  readonly assetName: string
  readonly store: CanvasStore
  readonly pictureCandidates: readonly NodeRecord[]
  readonly open: boolean
  readonly onToggleOpen: () => void
  readonly onClose: () => void
  readonly onRemove: () => void
  readonly onUpdateSelector: (selector: FrameSelector) => void
  readonly onSwapPicture: (pictureMention: string) => void
  readonly onJumpToShotFrame: (shotId: string, selector: FrameSelector) => void
}

function ShotFrameChip({
  plan,
  shot,
  refItem,
  index,
  chip,
  films,
  shotStatus,
  refSaving,
  assetName,
  store,
  pictureCandidates,
  open,
  onToggleOpen,
  onClose,
  onRemove,
  onUpdateSelector,
  onSwapPicture,
  onJumpToShotFrame,
}: ShotFrameChipProps) {
  const { client } = useConnection()
  const triggerRef = useRef<HTMLButtonElement>(null)
  const popoverRef = useRef<HTMLDivElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const [popoverStyle, setPopoverStyle] = useState<CSSProperties | null>(null)

  const fps = rateOf(plan)
  const { shotId: targetShotId, selector } = chip.shotFrame
  const targetShot = shotById(plan, targetShotId)
  const targetLabel = targetShot ? shotDisplayLabel(targetShot) : targetShotId
  const targetHasClip = clipsForShot(plan, targetShotId).length > 0

  const sourceFilm = playingFilmForShot(films, targetShotId)
  const ownFilms = filmsForShot(films, shot.id)
  const version = shotRefPictureVersion(refItem, sourceFilm, ownFilms, shotStatus)
  const projectId = store.projectId
  const pictureUrl =
    projectId && sourceFilm && version
      ? client.shotRefPicture(projectId, store.servedName(assetName), shot.id, index, version)
      : undefined
  const picture = useRefPicture(projectId, pictureUrl, refSaving)
  const notCut = picture.shows ? NOT_CUT[picture.shows] : undefined

  const maxS = targetShot ? maxKeyframeSeconds(targetShot.frames, fps) : 0
  const midS = targetShot ? Math.min(maxS, Math.round((targetShot.frames / 2 / fps) * 10) / 10) : 0
  const currentS = targetShot
    ? Math.min(maxS, Math.round((resolveSelectorFrame(targetShot, selector, fps) / fps) * 10) / 10)
    : 0
  const [draftS, setDraftS] = useState(currentS)
  const draftSRef = useRef(currentS)
  draftSRef.current = draftS

  useEffect(() => {
    setDraftS(currentS)
  }, [currentS, open])

  useLayoutEffect(() => {
    if (!open) {
      setPopoverStyle(null)
      return
    }
    const updatePosition = () => {
      const btn = triggerRef.current
      if (!btn) return
      const rect = btn.getBoundingClientRect()
      const vw = window.innerWidth
      const vh = window.innerHeight
      const margin = 10
      const width = Math.min(POPOVER_WIDTH, vw - margin * 2)
      const left = Math.max(margin, Math.min(vw - width - margin, rect.left))
      const spaceAbove = rect.top - margin
      const spaceBelow = vh - rect.bottom - margin
      if (spaceAbove >= 260 || spaceAbove >= spaceBelow) {
        setPopoverStyle({
          position: "fixed",
          bottom: Math.round(vh - rect.top + 8),
          left: Math.round(left),
          width,
          maxHeight: Math.max(180, Math.floor(spaceAbove - 8)),
          zIndex: 100,
        })
      } else {
        setPopoverStyle({
          position: "fixed",
          top: Math.round(rect.bottom + 8),
          left: Math.round(left),
          width,
          maxHeight: Math.max(180, Math.floor(spaceBelow - 8)),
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
  }, [open])

  useEffect(() => {
    if (!open) return
    const onPointerDown = (e: globalThis.PointerEvent) => {
      const target = e.target as Node
      if (triggerRef.current?.contains(target) || popoverRef.current?.contains(target)) return
      onClose()
    }
    const onKeyDown = (e: globalThis.KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault()
        e.stopPropagation()
        onClose()
      }
    }
    document.addEventListener("pointerdown", onPointerDown)
    document.addEventListener("keydown", onKeyDown)
    return () => {
      document.removeEventListener("pointerdown", onPointerDown)
      document.removeEventListener("keydown", onKeyDown)
    }
  }, [open, onClose])

  const isFirst =
    selector.by === "seconds"
      ? selector.at_s <= 0.05
      : selector.by === "frame"
        ? selector.frame === 0
        : false
  const isLast =
    selector.by === "last" ||
    Boolean(targetShot && !isFirst && resolveSelectorFrame(targetShot, selector, fps) >= targetShot.frames - 1)
  const isMid = !isFirst && !isLast && targetShot !== undefined && Math.abs(currentS - midS) <= 0.06
  const draftChanged = Math.abs(draftS - currentS) >= 0.05 || selector.by === "last"

  const commitSeconds = (seconds: number) => {
    if (!targetShot || !Number.isFinite(seconds)) return
    const clamped = Math.max(0, Math.min(maxS, Math.round(seconds * 100) / 100))
    if (selector.by === "seconds" && Math.abs(selector.at_s - clamped) < 1e-4) return
    onUpdateSelector({ by: "seconds", at_s: clamped })
  }

  const handleUploadPicture = (ev: ChangeEvent<HTMLInputElement>) => {
    const file = ev.target.files?.[0]
    ev.target.value = ""
    if (!file) return
    onClose()
    store.ports.placeFiles(
      { name: file.name, aspect: 16 / 9, ready: Promise.resolve(file) },
      {
        saved: (savedName) => {
          onSwapPicture(`<${savedName}>`)
        },
      },
      assetName,
    )
  }

  const popover =
    open && popoverStyle
      ? createPortal(
          <div
            ref={popoverRef}
            className="pin-frame-popover ref-frame-popover canvas-control"
            role="dialog"
            aria-label={`Change picture for ${chip.label}`}
            style={popoverStyle}
          >
            <div className="pin-frame-head">
              {picture.src && (
                <img
                  className="ref-frame-preview"
                  src={picture.src}
                  alt=""
                  draggable={false}
                  onError={picture.onError}
                />
              )}
              <div className="pin-frame-meta">
                <strong>{chip.label}</strong>
                <span className="ref-frame-sub">
                  From {targetLabel} · {formatFramePoint(selector)}
                </span>
                {notCut && <span className="ref-frame-sub">{notCut.why}</span>}
                {targetHasClip && (
                  <button
                    type="button"
                    className="ref-frame-jump"
                    onClick={() => {
                      onJumpToShotFrame(targetShotId, selector)
                      onClose()
                    }}
                  >
                    Show in timeline
                  </button>
                )}
              </div>
            </div>

            {targetShot && (
              <div className="pin-frame-section">
                <div className="pin-frame-section-row">
                  <span className="pin-frame-section-title">Another moment of {targetLabel}</span>
                  <div className="pin-anchor-pills" role="group" aria-label={`Moment in ${targetLabel}`}>
                    <button
                      type="button"
                      className={`pin-anchor-pill${isFirst ? " active" : ""}`}
                      onClick={() => onUpdateSelector({ by: "seconds", at_s: 0 })}
                    >
                      First
                    </button>
                    <button
                      type="button"
                      className={`pin-anchor-pill${isMid ? " active" : ""}`}
                      onClick={() => onUpdateSelector({ by: "seconds", at_s: midS })}
                    >
                      Middle
                    </button>
                    <button
                      type="button"
                      className={`pin-anchor-pill${isLast ? " active" : ""}`}
                      onClick={() => onUpdateSelector({ by: "last" })}
                    >
                      Last
                    </button>
                  </div>
                </div>

                {maxS > 0 && (
                  <div className="ref-time-row">
                    <input
                      type="range"
                      className="ref-time-slider"
                      aria-label={`Second in ${targetLabel}`}
                      min={0}
                      max={maxS}
                      step={0.1}
                      value={Math.max(0, Math.min(maxS, draftS))}
                      onChange={(e) => {
                        const n = Number(e.target.value)
                        if (Number.isFinite(n)) setDraftS(n)
                      }}
                      onPointerUp={() => commitSeconds(draftSRef.current)}
                      onTouchEnd={() => commitSeconds(draftSRef.current)}
                    />
                    <input
                      type="number"
                      className="shot-kf-time-input ref-time-input"
                      aria-label={`Second in ${targetLabel} (number)`}
                      min={0}
                      max={maxS}
                      step={0.1}
                      value={Number(draftS.toFixed(1))}
                      onChange={(e) => {
                        const n = Number(e.target.value)
                        if (Number.isFinite(n)) setDraftS(Math.max(0, Math.min(maxS, n)))
                      }}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") {
                          e.preventDefault()
                          commitSeconds(draftS)
                        }
                      }}
                    />
                    <span className="ref-time-unit">s</span>
                    <button
                      type="button"
                      className="tb ref-time-apply"
                      disabled={!draftChanged}
                      onClick={() => commitSeconds(draftS)}
                    >
                      Use
                    </button>
                  </div>
                )}

                {!sourceFilm && (
                  <p className="pin-frame-empty">
                    Render {targetLabel} ({formatDurationClean(targetShot.frames / fps)}) to see its picture here.
                  </p>
                )}
              </div>
            )}

            <div className="pin-frame-section">
              <div className="pin-frame-section-title">Or use a picture of your own</div>
              {pictureCandidates.length > 0 ? (
                <div className="pin-frame-targets">
                  {pictureCandidates.slice(0, 12).map((rec) => {
                    const file = shownOf(rec)
                    return (
                      <button
                        key={`own:${rec.id}`}
                        type="button"
                        className="tb pin-target-btn"
                        onClick={() => {
                          onSwapPicture(`<${rec.localName}>`)
                          onClose()
                        }}
                      >
                        {file?.sha256 && (
                          <span className="ref-chip-thumb" aria-hidden>
                            <Thumb sha256={file.sha256} cardWidth={48} />
                          </span>
                        )}
                        <span>{rec.localName}</span>
                      </button>
                    )
                  })}
                </div>
              ) : (
                <p className="pin-frame-empty">No pictures in this project yet.</p>
              )}
              <button
                type="button"
                className="tb pin-upload-btn"
                onClick={() => fileInputRef.current?.click()}
              >
                Upload a picture…
              </button>
            </div>
          </div>,
          document.body,
        )
      : null

  return (
    <>
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        style={{ display: "none" }}
        onChange={handleUploadPicture}
      />
      <span
        className={`ref-chip ref-chip-${chip.badgeClass}${open ? " active" : ""}`}
        style={
          chip.shotColor !== undefined
            ? ({ "--chip-shot-color": `var(--shot-${chip.shotColor})` } as CSSProperties)
            : undefined
        }
      >
        <button
          ref={triggerRef}
          type="button"
          className="ref-chip-body"
          aria-expanded={open}
          aria-haspopup="dialog"
          title={`Change frame or picture for ${chip.label}`}
          onClick={onToggleOpen}
        >
          {picture.src ? (
            <span className="ref-chip-thumb ref-chip-cutout-thumb" aria-hidden>
              <img src={picture.src} alt="" draggable={false} onError={picture.onError} />
            </span>
          ) : (
            <span className="ref-chip-dot" aria-hidden />
          )}
          <span className="ref-chip-name">{chip.label}</span>
          <span className="ref-chip-badge">{notCut?.badge ?? chip.badge}</span>
        </button>
        <button
          type="button"
          className="ref-chip-remove"
          aria-label={`Remove ${chip.label}`}
          title={`Remove ${chip.label}`}
          onClick={onRemove}
        >
          ×
        </button>
      </span>
      {popover}
    </>
  )
}

/**
 * Per-Shot Reference Tray for non-time-aligned inputs (`<Character>`, `<Image>`, loose `<Video>` Ref2VA,
 * cross-shot frame refs, and continuity subject cutouts). Never masquerades as a lower track.
 */
export function ReferenceTray({
  plan,
  shot,
  films,
  shotStatus,
  refSaving = false,
  assetName,
  store,
  onAddRef,
  onRemoveRef,
  onUpdateRefSelector,
  onSwapRefWithPicture,
  onJumpToShotFrame,
}: ReferenceTrayProps) {
  const [pickerOpen, setPickerOpen] = useState(false)
  const [openChipIndex, setOpenChipIndex] = useState<number | null>(null)
  const [dropActive, setDropActive] = useState(false)
  useSignal(store.names)
  const refs = shot.refs ?? []

  useEffect(() => {
    setOpenChipIndex(null)
  }, [shot.id])

  useEffect(() => {
    if (openChipIndex !== null && openChipIndex >= refs.length) {
      setOpenChipIndex(null)
    }
  }, [openChipIndex, refs.length])

  const canvasCandidates = [...new Set(store.namesLike("", assetName).map((n) => baseOf(n)))]
    .filter((name) => name !== assetName)
    .map((name) => store.get(name))
    .filter((rec): rec is NonNullable<typeof rec> => Boolean(rec?.asset && rec.asset.kind !== "text"))

  const pictureCandidates = canvasCandidates.filter(
    (rec) => rec.asset?.kind === "image" || Boolean(rec.asset?.fields?.character),
  )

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
      <span className="ref-tray-label">References</span>
      <div className="ref-tray-chips">
        {refs.length === 0 && (
          <span className="ref-tray-empty">Drop a character, image, video, or frame reference</span>
        )}
        {refs.map((ref, idx) => {
          const chip = resolveRefChip(plan, assetName, store, ref)
          if (chip.shotFrame) {
            return (
              <ShotFrameChip
                key={`${idx}:${chip.shotFrame.shotId}:${ref.kind}`}
                plan={plan}
                shot={shot}
                refItem={ref}
                index={idx}
                chip={chip as ResolvedChip & { readonly shotFrame: NonNullable<ResolvedChip["shotFrame"]> }}
                films={films}
                shotStatus={shotStatus}
                refSaving={refSaving}
                assetName={assetName}
                store={store}
                pictureCandidates={pictureCandidates}
                open={openChipIndex === idx}
                onToggleOpen={() => {
                  setPickerOpen(false)
                  setOpenChipIndex((cur) => (cur === idx ? null : idx))
                }}
                onClose={() => setOpenChipIndex((cur) => (cur === idx ? null : cur))}
                onRemove={() => {
                  setOpenChipIndex((cur) => (cur === idx ? null : cur))
                  onRemoveRef(idx)
                }}
                onUpdateSelector={(selector) => onUpdateRefSelector(ref, selector)}
                onSwapPicture={(mention) => onSwapRefWithPicture(ref, mention)}
                onJumpToShotFrame={onJumpToShotFrame}
              />
            )
          }
          return (
            <span
              key={`${idx}:${chip.label}`}
              className={`ref-chip ref-chip-${chip.badgeClass}`}
              style={
                chip.shotColor !== undefined
                  ? ({ "--chip-shot-color": `var(--shot-${chip.shotColor})` } as CSSProperties)
                  : undefined
              }
            >
              <button type="button" className="ref-chip-body" title={chip.label}>
                {chip.shotColor !== undefined && <span className="ref-chip-dot" aria-hidden />}
                {chip.sha256 && (
                  <span className="ref-chip-thumb" aria-hidden>
                    <Thumb sha256={chip.sha256} cardWidth={48} />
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
            onClick={() => {
              setOpenChipIndex(null)
              setPickerOpen((open) => !open)
            }}
          >
            + Add reference
          </button>
          {pickerOpen && (
            <div className="ref-picker-popover canvas-control" role="menu" aria-label="Add reference">
              {otherShots.length > 0 && (
                <div className="ref-picker-group">
                  <div className="ref-picker-heading">Other shots</div>
                  {otherShots.map((other) => {
                    const cycles = Boolean(wouldCreateCycle(plan, { fromShot: other.id, toShot: shot.id }))
                    return (
                      <button
                        key={other.id}
                        type="button"
                        role="menuitem"
                        className="ref-picker-item"
                        disabled={cycles}
                        title={cycles ? "Would create a loop" : `Use last frame of ${shotDisplayLabel(other)}`}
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
                        {cycles && <span className="ref-picker-hint">Would loop</span>}
                      </button>
                    )
                  })}
                </div>
              )}
              {canvasCandidates.length > 0 && (
                <div className="ref-picker-group">
                  <div className="ref-picker-heading">Project pictures &amp; media</div>
                  {canvasCandidates.slice(0, 12).map((rec) => {
                    const kind = rec.asset?.fields?.character
                      ? "Char"
                      : rec.asset?.kind === "video"
                        ? "Ref"
                        : rec.asset?.kind === "audio"
                          ? "Audio"
                          : "Img"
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
                <p className="ref-picker-empty">No other shots or media in this project yet.</p>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

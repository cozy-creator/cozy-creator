import { useEffect, useRef, useState } from "react"
import { Icon } from "../ui/Icon"
import { useSignal } from "../ui/signal"
import { autoToolForKind, isAutoTool } from "./autoRoute"
import type { NodeRecord } from "./CanvasStore"
import { useCanvasStore } from "./context"
import { fieldsOf } from "./controls"
import {
  activeFaceReferences,
  buildFaceRefTogglePatch,
  effectiveFaceValues,
  FACE_IDENTITY_FIELD,
  FACE_IDENTITY_LABELS,
  FACE_IDENTITY_MODES,
  FACE_IDENTITY_TOOLTIPS,
  FACE_IDENTITY_UI_ENABLED,
  faceIdentityWriteValue,
  faceRefKey,
  isMatchFacesOn,
  parseFaceIdentity,
  primaryImagePromptTarget,
  projectMediaCandidates,
  shouldShowFaceIdentity,
  type FaceIdentityMode,
} from "./faceIdentity"
import { Thumb } from "./Media"
import { useClosesInPlace } from "./RenderOnNew"
import { valuesOf } from "./shown"
import "./FocusParameters.css"

/** Focus model-bar `Face: Off / Refine / Lock` control with inline reference face image picker.
 *  Available on supported image and video generation cards when composing in Focus. */
export function FaceIdentityControl({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  useSignal(store.names)
  const [pickerOpen, setPickerOpen] = useState(false)
  const wrapRef = useRef<HTMLDivElement>(null)

  const assetTool = view.asset?.tool ?? ""
  useEffect(() => {
    setPickerOpen(false)
  }, [name, assetTool])

  useClosesInPlace(
    pickerOpen,
    (element) => Boolean(wrapRef.current?.contains(element)),
    () => setPickerOpen(false),
  )

  if (!FACE_IDENTITY_UI_ENABLED || !view.asset?.tool) return null
  const tool = isAutoTool(view.asset.tool) ? autoToolForKind(view.asset.kind) : tools.get(view.asset.tool)
  const fields = fieldsOf(view.asset, tools)
  const values = valuesOf(view)
  const effectiveValues = effectiveFaceValues(fields, values, view.asset.tool)
  const resolveKind = (mention: string) => {
    const ref = store.mentionOf(mention, name)
    if (!ref || ref.gone) return undefined
    return store.kindOf(mention, name)
  }

  const candidates = projectMediaCandidates({
    names: store.namesLike("", name),
    kindOf: resolveKind,
    fileOf: (mention) => store.fileOf(mention, name),
    accept: "image",
  })

  if (
    !shouldShowFaceIdentity({
      view,
      tool,
      fields,
      values: effectiveValues,
      resolveKind,
      hasImageCandidates: candidates.length > 0,
    })
  ) {
    return null
  }

  const rawValue = values[FACE_IDENTITY_FIELD]
  const mode = parseFaceIdentity(rawValue)
  const matchOn = isMatchFacesOn(mode)
  const activeRefs = activeFaceReferences(fields, effectiveValues, resolveKind)
  const activeKeys = new Set(activeRefs.map((ref) => faceRefKey(ref)))
  const primaryRefFile = activeRefs.length > 0 ? store.fileOf(activeRefs[0], name) : null
  const primarySha = primaryRefFile && !primaryRefFile.absent && primaryRefFile.field === "image" ? primaryRefFile.sha256 : undefined
  const promptTarget = primaryImagePromptTarget(fields)

  const selectMode = (nextMode: FaceIdentityMode) => {
    if (nextMode === "off") {
      setPickerOpen(false)
      if (mode !== "off") void store.setField(name, FACE_IDENTITY_FIELD, faceIdentityWriteValue("off"))
      return
    }
    if (nextMode !== mode) {
      void store.setField(name, FACE_IDENTITY_FIELD, faceIdentityWriteValue(nextMode))
    }
    if (activeRefs.length === 0 && promptTarget) {
      setPickerOpen(true)
    }
  }

  const toggleFaceRef = (mention: string) => {
    const isSelected = activeKeys.has(faceRefKey(mention))
    const patch = buildFaceRefTogglePatch({
      fields,
      values,
      toolId: view.asset?.tool,
      mention,
      isSelected,
    })
    if (Object.keys(patch).length > 0) {
      void store.setFields(name, patch)
    }
  }

  const refButtonLabel =
    activeRefs.length === 0 ? "Pick face" : activeRefs.length === 1 ? activeRefs[0] : `${activeRefs[0]} +${activeRefs.length - 1}`

  return (
    <div
      ref={wrapRef}
      className={`face-id-bar canvas-control ${matchOn ? "is-on" : ""}`}
      data-face-identity={mode}
    >
      <span
        className="face-id-label"
        title="Face identity preservation: Off (no face post-pass), Refine (zoomed face detail refinement), Lock (post-gen face identity swap)"
      >
        Face
      </span>
      <div className="face-id-modes" role="radiogroup" aria-label="Face identity">
        {FACE_IDENTITY_MODES.map((option) => {
          const active = mode === option
          return (
            <button
              key={option}
              type="button"
              role="radio"
              aria-checked={active}
              data-face-mode={option}
              className={`face-id-seg canvas-control ${active ? "on" : ""} ${active && option === "lock" ? "is-lock" : ""}`}
              title={FACE_IDENTITY_TOOLTIPS[option]}
              onClick={() => selectMode(option)}
            >
              {FACE_IDENTITY_LABELS[option]}
            </button>
          )
        })}
      </div>
      {matchOn && promptTarget && (
        <button
          type="button"
          className={`face-id-ref-btn canvas-control ${activeRefs.length === 0 ? "needs-ref" : ""}`}
          aria-haspopup="listbox"
          aria-expanded={pickerOpen}
          aria-label={
            activeRefs.length > 0 ? `Reference face: ${activeRefs.join(", ")}` : "Pick reference face image"
          }
          title={
            activeRefs.length > 0
              ? `Reference face: ${activeRefs.join(", ")} — click to add or change`
              : "Pick a reference face image from this project"
          }
          onClick={() => setPickerOpen((was) => !was)}
        >
          {primarySha ? (
            <span className="face-id-ref-thumb" aria-hidden="true">
              <Thumb sha256={primarySha} cardWidth={48} />
            </span>
          ) : (
            <Icon name="picture" />
          )}
          <span className="face-id-ref-name">{refButtonLabel}</span>
          <span className="face-id-caret" aria-hidden="true">▾</span>
        </button>
      )}
      {matchOn && pickerOpen && (
        <div
          className="face-id-picker canvas-control"
          role="listbox"
          aria-label="Reference face images"
          aria-multiselectable="true"
          onPointerDown={(event) => event.stopPropagation()}
          onClick={(event) => event.stopPropagation()}
        >
          <div className="face-id-picker-head">
            <span className="face-id-picker-title">Reference face</span>
            <span className="face-id-picker-hint">
              {mode === "lock" ? "Face lock target" : "Face detailer ref"}
            </span>
          </div>
          {candidates.length > 0 ? (
            <div className="face-id-picker-list">
              {candidates.map((candidate) => {
                const selected = activeKeys.has(faceRefKey(candidate.mention))
                return (
                  <button
                    key={candidate.mention}
                    type="button"
                    role="option"
                    aria-selected={selected}
                    data-face-ref={candidate.mention}
                    className={`face-id-picker-option canvas-control ${selected ? "selected" : ""}`}
                    onClick={() => toggleFaceRef(candidate.mention)}
                  >
                    <span className="face-id-picker-thumb" aria-hidden="true">
                      {candidate.sha256 ? <Thumb sha256={candidate.sha256} cardWidth={64} /> : <Icon name="picture" />}
                    </span>
                    <span className="face-id-picker-name">{candidate.label}</span>
                    {selected && (
                      <span className="face-id-picker-check" aria-hidden="true">
                        <Icon name="check" />
                      </span>
                    )}
                  </button>
                )
              })}
            </div>
          ) : (
            <p className="face-id-picker-empty">
              No image assets on this canvas yet — drop a portrait image onto the canvas or type &lt;name&gt; in the prompt.
            </p>
          )}
        </div>
      )}
    </div>
  )
}

import { useEffect, useRef, useState } from "react"
import { Icon } from "../ui/Icon"
import { useSignal } from "../ui/signal"
import { autoToolForKind, isAutoTool } from "./autoRoute"
import type { ElementView } from "./CanvasStore"
import { useCanvasStore } from "./context"
import { fieldsOf } from "./controls"
import {
  activeFaceReferences,
  FACE_IDENTITY_FIELD,
  FACE_IDENTITY_LABELS,
  FACE_IDENTITY_MODES,
  FACE_IDENTITY_TOOLTIPS,
  faceIdentityWriteValue,
  faceRefKey,
  isMatchFacesOn,
  parseFaceIdentity,
  primaryImagePromptTarget,
  projectMediaCandidates,
  shouldShowFaceIdentity,
  toggleFaceReferenceInText,
  type FaceIdentityMode,
} from "./faceIdentity"
import { Thumb } from "./Media"
import { useClosesInPlace } from "./RenderOnNew"
import { valuesOf } from "./shown"
import { rowsIn } from "./text"
import "./FocusParameters.css"

/** Focus model-bar `Face: Off / Refine / Lock` control with inline reference face image picker.
 *  Available on supported image and video generation cards when composing in Focus. */
export function FaceIdentityControl({ name, view }: { name: string; view: ElementView }) {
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

  if (!view.asset?.tool) return null
  const tool = isAutoTool(view.asset.tool) ? autoToolForKind(view.asset.kind) : tools.get(view.asset.tool)
  const fields = fieldsOf(view.asset, tools)
  const values = valuesOf(view)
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

  if (!shouldShowFaceIdentity({ view, tool, fields, values, resolveKind, hasImageCandidates: candidates.length > 0 })) {
    return null
  }

  const rawValue = values[FACE_IDENTITY_FIELD]
  const mode = parseFaceIdentity(rawValue)
  const matchOn = isMatchFacesOn(mode)
  const activeRefs = activeFaceReferences(fields, values, resolveKind)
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
    const key = faceRefKey(mention)
    const isSelected = activeKeys.has(key)

    if (isSelected) {
      for (const field of fields) {
        if (field.type === "prompt" && typeof values[field.field] === "string") {
          const { next, added } = toggleFaceReferenceInText(values[field.field] as string, mention)
          if (!added) {
            void store.setField(name, field.field, next)
            return
          }
        } else if (field.type === "group" && field.list && field.members?.length) {
          const rows = rowsIn(values[field.field])
          let changed = false
          const nextRows = rows.map((row) => {
            let nextRow = row
            for (const member of field.members ?? []) {
              if (member.type !== "prompt" || typeof row[member.field] !== "string") continue
              const { next, added } = toggleFaceReferenceInText(row[member.field] as string, mention)
              if (!added) {
                changed = true
                nextRow = { ...nextRow, [member.field]: next }
              }
            }
            return nextRow
          })
          if (changed) {
            void store.setField(name, field.field, nextRows)
            return
          }
        }
      }
    }

    if (!promptTarget) return
    if (!promptTarget.member) {
      const current = typeof values[promptTarget.field] === "string" ? (values[promptTarget.field] as string) : ""
      const { next } = toggleFaceReferenceInText(current, mention)
      void store.setField(name, promptTarget.field, next)
      return
    }
    const rows = rowsIn(values[promptTarget.field])
    const firstRow = rows[0] ?? {}
    const current = typeof firstRow[promptTarget.member] === "string" ? (firstRow[promptTarget.member] as string) : ""
    const { next } = toggleFaceReferenceInText(current, mention)
    const nextRows = rows.length ? [{ ...firstRow, [promptTarget.member]: next }, ...rows.slice(1)] : [{ [promptTarget.member]: next }]
    void store.setField(name, promptTarget.field, nextRows)
  }

  const refButtonLabel =
    activeRefs.length === 0 ? "Pick face" : activeRefs.length === 1 ? activeRefs[0] : `${activeRefs[0]} +${activeRefs.length - 1}`

  return (
    <div
      ref={wrapRef}
      className={`face-id-bar canvas-control ${matchOn ? "is-on" : ""}`}
      data-face-identity={mode}
    >
      <span className="face-id-label">Face</span>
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

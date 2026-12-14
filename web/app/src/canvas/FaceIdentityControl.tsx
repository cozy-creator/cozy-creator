import { useSignal } from "../ui/signal"
import { autoToolForKind, isAutoTool } from "./autoRoute"
import type { ElementView } from "./CanvasStore"
import { useCanvasStore } from "./context"
import { fieldsOf } from "./controls"
import {
  FACE_IDENTITY_FIELD,
  FACE_IDENTITY_LOCK_TOOLTIP,
  FACE_IDENTITY_REFINE_TOOLTIP,
  isMatchFacesOn,
  isStrongLockOn,
  parseFaceIdentity,
  shouldShowFaceIdentity,
  toggleMatchFaces,
  toggleStrongLock,
} from "./faceIdentity"
import { valuesOf } from "./shown"
import "./FocusParameters.css"

/** Compact Focus model-bar toggle for universal `face_identity` (`"off" | "refine" | "lock"`).
 *  Hidden unless the focused image-generation card references at least one plain `<name>` image
 *  (or already has a saved non-`"off"` setting so the user can turn it off cleanly). */
export function FaceIdentityControl({ name, view }: { name: string; view: ElementView }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  useSignal(store.names)

  if (!view.asset?.tool) return null
  const tool = isAutoTool(view.asset.tool) ? autoToolForKind(view.asset.kind) : tools.get(view.asset.tool)
  const fields = fieldsOf(view.asset, tools)
  const values = valuesOf(view)
  const resolveKind = (mention: string) => {
    const ref = store.mentionOf(mention, name)
    if (!ref || ref.gone) return undefined
    return store.kindOf(mention, name)
  }

  if (!shouldShowFaceIdentity({ view, tool, fields, values, resolveKind })) return null

  const rawValue = values[FACE_IDENTITY_FIELD]
  const mode = parseFaceIdentity(rawValue)
  const matchOn = isMatchFacesOn(mode)
  const lockOn = isStrongLockOn(mode)

  return (
    <div
      className={`face-id-bar canvas-control ${matchOn ? "is-on" : ""}`}
      role="group"
      aria-label="Face identity"
      data-face-identity={mode}
    >
      <button
        type="button"
        className={`face-id-toggle canvas-control ${matchOn ? "on" : ""}`}
        aria-pressed={matchOn}
        title={FACE_IDENTITY_REFINE_TOOLTIP}
        onClick={() => void store.setField(name, FACE_IDENTITY_FIELD, toggleMatchFaces(rawValue))}
      >
        <span className={`face-id-check ${matchOn ? "checked" : ""}`} aria-hidden="true">
          {matchOn && (
            <svg viewBox="0 0 12 12" width="10" height="10" fill="none">
              <path
                d="M2.25 6.3 4.8 8.85 9.75 3.4"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          )}
        </span>
        <span>Match faces</span>
      </button>
      {matchOn && (
        <button
          type="button"
          className={`face-id-lock canvas-control ${lockOn ? "on" : ""}`}
          aria-pressed={lockOn}
          title={
            lockOn
              ? FACE_IDENTITY_LOCK_TOOLTIP
              : `${FACE_IDENTITY_LOCK_TOOLTIP} (currently ${FACE_IDENTITY_REFINE_TOOLTIP})`
          }
          onClick={() => void store.setField(name, FACE_IDENTITY_FIELD, toggleStrongLock(rawValue))}
        >
          Strong lock
        </button>
      )}
    </div>
  )
}

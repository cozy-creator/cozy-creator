import { createPortal } from "react-dom"
import { Icon } from "../../ui/Icon"
import { RenderButton } from "../AssetEdit"
import { useCanvasStore } from "../context"
import type { NodeRecord } from "../state"

/** In Focus, on the title row's flex layout, the same for every tool: Crop / Edit Frame and Render, never hidden while a take renders. */
export function FocusActions({
  view,
  name,
  canCrop,
  savingCrop,
  cropping,
  editMode,
  onToggleCrop,
  actionsSlot,
}: {
  view: NodeRecord
  name: string
  canCrop?: boolean
  savingCrop?: boolean
  cropping?: boolean
  editMode?: boolean
  onToggleCrop?: () => void
  actionsSlot?: HTMLDivElement | null
}) {
  const store = useCanvasStore()
  const hasTool = Boolean(view.asset?.tool)
  const attachedTo = view.ui.attachedTo
  if (!hasTool && !canCrop && !attachedTo) return null
  if (!actionsSlot) return null
  const content = (
    <div className="focus-actions canvas-control">
      {attachedTo && (
        <span className="focus-attach-pill">
          Attached to {attachedTo}
          <button
            type="button"
            className="focus-detach"
            title={`Detach from ${attachedTo}`}
            onClick={() => store.detachNote(name)}
          >
            Detach
          </button>
        </span>
      )}
      {canCrop && onToggleCrop && (
        <button
          type="button"
          className={`tb focus-crop ${cropping ? "on" : ""}`}
          aria-label={
            cropping
              ? editMode
                ? "Exit edit frame"
                : "Exit crop mode"
              : editMode
                ? "Edit frame: crop or outpaint"
                : hasTool
                  ? "Crop or outpaint image"
                  : "Crop image"
          }
          aria-pressed={Boolean(cropping)}
          disabled={savingCrop}
          title={
            savingCrop
              ? "Saving the crop…"
              : cropping
              ? "Exit frame editor (Esc)"
              : editMode
                ? "Crop, outpaint, or reposition original image"
                : hasTool
                  ? "Crop or outpaint frame"
                  : "Crop image"
          }
          onClick={onToggleCrop}
        >
          <Icon name="crop" />
          {editMode ? "Edit Frame" : "Crop"}
        </button>
      )}
      {hasTool && <RenderButton name={name} view={view} />}
    </div>
  )
  return createPortal(content, actionsSlot)
}

import { createPortal } from "react-dom"
import { Icon } from "../../ui/Icon"
import { RenderButton } from "../AssetEdit"
import type { NodeRecord } from "../state"

/** In Focus, on the title row's flex layout, the same for every tool: Crop and Render, never hidden while a take renders. */
export function FocusActions({
  view,
  name,
  canCrop,
  saving,
  cropping,
  onToggleCrop,
  actionsSlot,
}: {
  view: NodeRecord
  name: string
  canCrop?: boolean
  saving?: boolean
  cropping?: boolean
  onToggleCrop?: () => void
  actionsSlot?: HTMLDivElement | null
}) {
  const hasTool = Boolean(view.asset?.tool)
  if (!hasTool && !canCrop) return null
  if (!actionsSlot) return null
  const content = (
    <div className="focus-actions canvas-control">
      {canCrop && onToggleCrop && (
        <button
          type="button"
          className={`tb focus-crop ${cropping ? "on" : ""}`}
          aria-label={cropping ? "Close crop" : "Crop"}
          aria-pressed={Boolean(cropping)}
          disabled={saving}
          title={saving ? "Saving the picture…" : cropping ? "Close (Esc)" : hasTool ? "Crop, or make more around it" : "Crop"}
          onClick={onToggleCrop}
        >
          <Icon name="crop" />
          Crop
        </button>
      )}
      {hasTool && <RenderButton name={name} view={view} />}
    </div>
  )
  return createPortal(content, actionsSlot)
}

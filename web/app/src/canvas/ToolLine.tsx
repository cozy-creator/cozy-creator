import type { NodeRecord } from "./CanvasStore"
import { AnimatePresence } from "framer-motion"
import { type CSSProperties, useEffect, useRef, useState } from "react"
import { Icon } from "../ui/Icon"
import { useSignal } from "../ui/signal"
import { AUTO_TOOL_LABEL, AUTO_TOOL_TOOLTIP, isAutoTool } from "./autoRoute"
import { AutoRouteBadge } from "./AutoRouteBadge"
import { useCanvasStore, useElement } from "./context"
import { FaceIdentityControl } from "./FaceIdentityControl"
import { MegapixelsBarControl } from "./MegapixelsControl"
import { ModelPicker, visibleSlotsOf } from "./ModelPicker"
import { ModelConfig, activeModelRows, activeRewriterFor } from "./ModelConfig"
import { modelSwitcherOptions } from "./palette"
import { useClosesInPlace } from "./RenderOnNew"
import { toolName } from "./shown"

/** Model selector chip for the box's active tool, with opt-in `Auto` (`cozy/auto`) at top for image/video/audio cards,
 *  and an X that takes the tool off without deleting the node (Paul, 11-16). */
function ToolName({ name }: { name: string }) {
  const store = useCanvasStore()
  const view = useElement(name)
  const tools = useSignal(store.tools)
  const [open, setOpen] = useState(false)
  const wrapRef = useRef<HTMLSpanElement>(null)
  const asset = view?.asset
  useEffect(() => {
    setOpen(false)
  }, [name, asset?.tool])
  useClosesInPlace(
    open,
    (element) => Boolean(wrapRef.current?.contains(element)),
    () => setOpen(false),
  )
  if (!asset?.tool) return null
  const auto = isAutoTool(asset.tool)
  const tool = tools.get(asset.tool)
  const displayName = auto ? AUTO_TOOL_LABEL : tool ? toolName(tool) : asset.tool
  const options = asset.timeline ? [] : modelSwitcherOptions(asset, tools)
  const canSwitch = !asset.timeline && options.length > 0
  const tooltip = auto
    ? AUTO_TOOL_TOOLTIP
    : tool?.source
      ? `${asset.tool}, from source: ${tool.source}`
      : asset.tool

  const selectTool = (nextToolId: string) => {
    setOpen(false)
    if ((isAutoTool(nextToolId) && auto) || nextToolId === asset.tool) return
    store.setTool(name, nextToolId)
  }

  return (
    <span ref={wrapRef} className={`image-tool ${auto ? "is-auto" : ""}`} title={tooltip}>
      {canSwitch ? (
        <button
          type="button"
          className="tool-switcher-trigger canvas-control"
          aria-haspopup="listbox"
          aria-expanded={open}
          aria-label={`Model: ${displayName}`}
          title={tooltip}
          onClick={() => setOpen((was) => !was)}
        >
          {auto ? (
            <span className="image-tool-name image-tool-auto-chip">
              <Icon name="touch" />
              <span>{AUTO_TOOL_LABEL}</span>
            </span>
          ) : (
            <span className="image-tool-name">{displayName}</span>
          )}
          {!auto && tool?.source && (
            <span className="image-tool-source" title={`From source: ${tool.source}`}>
              from source
            </span>
          )}
          <span className="tool-switcher-caret" aria-hidden="true">▾</span>
        </button>
      ) : (
        <>
          <span className={`image-tool-name ${auto ? "image-tool-auto-chip" : ""}`}>{displayName}</span>
          {!auto && tool?.source && (
            <span className="image-tool-source" title={`From source: ${tool.source}`}>
              from source
            </span>
          )}
        </>
      )}
      <button
        type="button"
        title={`Take ${displayName} off`}
        aria-label={`Remove ${asset.kind} tool`}
        onClick={() => {
          setOpen(false)
          store.takeToolOff(name)
        }}
      >
        <Icon name="close" />
      </button>
      {canSwitch && open && (
        <div
          className="tool-switcher-menu canvas-control"
          role="listbox"
          aria-label={`Choose ${asset.kind} model`}
          onPointerDown={(event) => event.stopPropagation()}
          onClick={(event) => event.stopPropagation()}
        >
          {options.map((option, index) => {
            const selected = option.isAuto ? auto : asset.tool === option.id
            const showDividerAfter = option.isAuto && index < options.length - 1
            return (
              <div key={option.id} className={showDividerAfter ? "tool-switcher-group-top" : undefined}>
                <button
                  type="button"
                  role="option"
                  aria-selected={selected}
                  data-tool-option={option.id}
                  data-auto-option={option.isAuto ? "true" : undefined}
                  className={`tool-switcher-option canvas-control ${option.isAuto ? "is-auto" : ""} ${selected ? "selected" : ""}`}
                  onClick={() => selectTool(option.id)}
                >
                  <span className="tool-switcher-option-main">
                    <span className="tool-switcher-option-label">
                      {option.isAuto && <Icon name="touch" />}
                      <span>{option.label}</span>
                    </span>
                    {option.isAuto && option.hint && (
                      <span className="tool-switcher-option-hint">{option.hint}</span>
                    )}
                  </span>
                  {selected && (
                    <span className="tool-switcher-option-check" aria-hidden="true">
                      <Icon name="check" />
                    </span>
                  )}
                </button>
              </div>
            )
          })}
        </div>
      )}
    </span>
  )
}

/** Models & LoRAs, the same for every tool with model slots: it opens the one picker, in place under the tool, and closes it. */
function ModelsButton({ name, open, onToggle }: { name: string; open: boolean; onToggle(): void }) {
  const store = useCanvasStore()
  const view = useElement(name)
  const tools = useSignal(store.tools)
  if (isAutoTool(view?.asset?.tool)) return null
  const tool = tools.get(view?.asset?.tool ?? "")
  if (!visibleSlotsOf(tool).length && !tool?.native_rewriter) return null
  const count = activeModelRows(store, name, view, tool).length + (activeRewriterFor(store, name, tool) ? 1 : 0)
  return (
    <button
      type="button"
      className={`image-models ${count > 0 ? "has-overrides" : ""}`}
      aria-label={count > 0 ? `Models and LoRAs (${count} active)` : "Models and LoRAs"}
      aria-expanded={open}
      onClick={onToggle}
    >
      Models &amp; LoRAs{count > 0 && <span className="override-count">{count}</span>}
    </button>
  )
}

/** Beneath every node with a tool, the same for every tool and kind (Paul, 11-12: "We should make this a standard type of interface"): its
 *  tool, Models & LoRAs beside it, and the models and LoRAs set listed under them. Nothing of models or LoRAs is inside the card. */
export function ToolLine({ name, view, width }: { name: string; view: NodeRecord; width: number }) {
  const [picking, setPicking] = useState(false)
  const auto = isAutoTool(view.asset?.tool)
  useEffect(() => {
    if (auto) setPicking(false)
  }, [auto])
  if (!view.asset?.tool) return null
  return (
    <div className="image-controls tool-line canvas-control" style={{ "--image-control-width": `${width}px` } as CSSProperties}>
      <div className="image-version-row">
        <ToolName name={name} />
        <MegapixelsBarControl name={name} view={view} />
        <FaceIdentityControl name={name} view={view} />
        {!auto && <ModelsButton name={name} open={picking} onToggle={() => setPicking((now) => !now)} />}
      </div>
      <AnimatePresence>
        {!auto && picking && <ModelPicker key="picker" name={name} onClose={() => setPicking(false)} />}
      </AnimatePresence>
      {!auto && <ModelConfig name={name} />}
      <AutoRouteBadge name={name} view={view} />
    </div>
  )
}

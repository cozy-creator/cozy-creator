import type { ElementView } from "./CanvasStore"
import { AnimatePresence } from "framer-motion"
import { type CSSProperties, useState } from "react"
import { Icon } from "../ui/Icon"
import { useSignal } from "../ui/signal"
import { useCanvasStore, useElement } from "./context"
import { FaceIdentityControl } from "./FaceIdentityControl"
import { MegapixelsBarControl } from "./MegapixelsControl"
import { ModelPicker, slotsOf } from "./ModelPicker"
import { ModelConfig, activeModelRows } from "./ModelConfig"
import { toolName } from "./shown"

/** What makes a box, named once as the canvas names it, "<Package> · <Tool>", with an X that takes it off: closing it, nothing deleted (Paul, 11-16). */
function ToolName({ name }: { name: string }) {
  const store = useCanvasStore()
  const view = useElement(name)
  const tools = useSignal(store.tools)
  const asset = view?.asset
  if (!asset?.tool) return null
  const tool = tools.get(asset.tool)
  return (
    <span className="image-tool" title={tool?.source ? `${asset.tool}, from source: ${tool.source}` : asset.tool}>
      <span className="image-tool-name">{tool ? toolName(tool) : asset.tool}</span>
      {tool?.source && <span className="image-tool-source" title={`From source: ${tool.source}`}>from source</span>}
      <button type="button" title={`Take ${tool ? toolName(tool) : asset.tool} off`} aria-label={`Remove ${asset.kind} tool`} onClick={() => store.takeToolOff(name)}><Icon name="close" /></button>
    </span>
  )
}

/** Overrides (models & LoRAs), the same for every tool with model slots: it opens the one picker, in place under the tool, and closes it. */
function ModelsButton({ name, open, onToggle }: { name: string; open: boolean; onToggle(): void }) {
  const store = useCanvasStore()
  const view = useElement(name)
  const tools = useSignal(store.tools)
  const tool = tools.get(view?.asset?.tool ?? "")
  if (!slotsOf(tool).length) return null
  const count = activeModelRows(store, name, view, tool).filter((row) => !row.ruled).length
  return (
    <button
      type="button"
      className={`image-models ${count > 0 ? "has-overrides" : ""}`}
      aria-label={count > 0 ? `Overrides (${count} active)` : "Overrides"}
      aria-expanded={open}
      onClick={onToggle}
    >
      Overrides{count > 0 && <span className="override-count">{count}</span>}
    </button>
  )
}

/** Beneath every node with a tool, the same for every tool and kind (Paul, 11-12: "We should make this a standard type of interface"): its
 *  tool, Models & LoRAs beside it, and the models and LoRAs set listed under them. Nothing of models or LoRAs is inside the card. */
export function ToolLine({ name, view, width }: { name: string; view: ElementView; width: number }) {
  const [picking, setPicking] = useState(false)
  if (!view.asset?.tool) return null
  return (
    <div className="image-controls tool-line canvas-control" style={{ "--image-control-width": `${width}px` } as CSSProperties}>
      <div className="image-version-row">
        <ToolName name={name} />
        <MegapixelsBarControl name={name} view={view} />
        <FaceIdentityControl name={name} view={view} />
        <ModelsButton name={name} open={picking} onToggle={() => setPicking((now) => !now)} />
      </div>
      <AnimatePresence>
        {picking && <ModelPicker key="picker" name={name} onClose={() => setPicking(false)} />}
      </AnimatePresence>
      <ModelConfig name={name} />
    </div>
  )
}

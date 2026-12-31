import { type ReactNode, useRef, useState } from "react"
import { Link } from "react-router-dom"
import { STANDARD_RATIOS } from "../api/calcifer"
import { useTo } from "../app/Shell"
import { Icon } from "../ui/Icon"
import { useSignal } from "../ui/signal"
import { AssetEdit } from "./AssetEdit"
import { lookupTool } from "./autoRoute"
import { FocusStatus } from "./card/FocusFooter"
import { autoWords, type CardViewModel, partsMade, shapeFallback } from "./cardViewModel"
import { useCanvasStore } from "./context"
import { fieldsOf } from "./controls"
import { DraftCall, SetPills } from "./DraftCall"
import { useFocusLayer } from "./FocusFrame"
import { ComingLine, DraftLine } from "./FocusLine"
import { ratioBoundsOf } from "./focusResizeMath"
import { MegapixelsBarControl } from "./MegapixelsControl"
import { activeModelRows, ModelConfig } from "./ModelConfig"
import { ModelPicker, visibleSlotsOf } from "./ModelPicker"
import { ratioWords } from "./ratios"
import { RunsLine } from "./RunsLine"
import { beingMade } from "./Segments"
import { makingRun, ratioOf } from "./shown"
import type { NodeRecord } from "./state"
import { TakeWords } from "./TakeWords"
import { ToolName } from "./ToolLine"
import "./FocusSettings.css"

const Row = ({ label, children }: { label: string; children: ReactNode }) => (
  <div className="fs-row">
    <span>{label}</span>
    {children}
  </div>
)

/** The model, and in its list this model's checkpoint and LoRAs and where others are found. */
function Model({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  const to = useTo()
  const [picking, setPicking] = useState(false)
  const own = useRef<HTMLDivElement>(null)
  const tool = lookupTool(tools, view.asset?.tool, view.asset?.kind)
  const set = activeModelRows(store, name, view, tool)
  const slots = visibleSlotsOf(tool).length > 0
  return (
    <div ref={own} className="fs-model">
      <ToolName name={name}>
        {(close) => (
          <>
            {slots && (
              <button
                type="button"
                className="tool-switcher-option canvas-control"
                onClick={() => {
                  close()
                  setPicking(true)
                }}
              >
                <span>Checkpoint and LoRAs</span>
                <span className="muted">{set.length ? `${set.length} set` : "Standard"}</span>
              </button>
            )}
            <Link className="tool-switcher-option" to={`${to("packages")}?tab=browse`} onClick={close}>
              Find other models
            </Link>
          </>
        )}
      </ToolName>
      {picking && <ModelPicker name={name} onClose={() => setPicking(false)} />}
    </div>
  )
}

/** The shape it makes, as its corner sets it too. */
function ShapeRow({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  const field = view.asset && fieldsOf(view.asset, tools).find((held) => held.type === "shape")
  if (!field) return null
  const held = store.valueOf(name, field.field)
  const own = typeof held === "string" && ratioOf(held) ? held : ""
  const listed = (field.ratios ?? []).filter((ratio): ratio is string => typeof ratio === "string" && ratioOf(ratio) !== undefined)
  const { minRatio, maxRatio } = ratioBoundsOf(field)
  const offered = listed.length ? listed : STANDARD_RATIOS.filter((ratio) => ratioOf(ratio)! >= minRatio && ratioOf(ratio)! <= maxRatio)
  const ratios = own && !offered.includes(own) ? [own, ...offered] : offered
  const fallback = shapeFallback(field)
  return (
    <Row label="Shape">
      <span className="fs-pick">
        <select
          aria-label="Shape"
          value={own || (field.auto ? "" : fallback)}
          onChange={(event) => (event.target.value ? void store.setField(name, field.field, event.target.value) : store.unshape(name, field.field))}
        >
          {field.auto && <option value="">{autoWords(view)}</option>}
          {ratios.map((ratio) => (
            <option key={ratio} value={ratio}>
              {ratioWords(ratio)}
            </option>
          ))}
        </select>
        <Icon name="down" />
      </span>
    </Row>
  )
}

/** Below the picture and as wide as it (cl-1927): what the next one is set to, or how the one in view was made; under both, what's to be done
 *  about its render. */
export function FocusSettings({ name, view, vm, onToggleCrop }: { name: string; view: NodeRecord; vm: CardViewModel; onToggleCrop(): void }) {
  const store = useCanvasStore()
  const layer = useFocusLayer()
  const status = <FocusStatus name={name} view={view} vm={vm} />
  if (!vm.showToolLine)
    return (
      <>
        <TakeWords name={name} view={view} number={vm.inspectedVersion} line={view.asset?.kind === "video" && (vm.isWatching || beingMade(view)) && !partsMade(view) ? <ComingLine view={view} run={makingRun(view)} /> : vm.plays && <div ref={layer?.setPart} className="fs-part" />} />
        {status}
      </>
    )
  const line = view.asset?.kind === "video" && (store.editTargetOf(name) ? <div ref={layer?.setPart} className="fs-part" /> : <DraftLine name={name} view={view} />)
  // A file with no model yet has only that to choose.
  if (!view.asset?.tool)
    return (
      <>
        <section className="fs-panel" aria-label="Settings">
          <b>Settings</b>
          <div className="fs-rows">
            <Row label="Model">
              <Model name={name} view={view} />
            </Row>
          </div>
        </section>
        {status}
      </>
    )
  return (
    <>
      <SetPills name={name} view={view} vm={vm} model={<Model name={name} view={view} />}>
        <div className="fs-rows">
          <ShapeRow name={name} view={view} />
          <MegapixelsBarControl name={name} view={view} row={(label, control) => <Row label={label}>{control}</Row>} />
          {vm.canCrop && (
            <Row label="Frame">
              <button type="button" className="fs-open" disabled={vm.saving} title={vm.saving ? "Saving the picture…" : "Crop, expand or move the picture that's edited"} onClick={onToggleCrop}>
                {vm.savedFramePill?.label ?? "Whole picture"}
                <Icon name="crop" />
              </button>
            </Row>
          )}
          {vm.showAssetEdit && <AssetEdit name={name} view={view} editing={vm.editing} only="settings" />}
        </div>
        <ModelConfig name={name} />
      </SetPills>
      <section className="fs-panel" aria-label="What it's made with">
        {line}
        {vm.showAssetEdit && <AssetEdit name={name} view={view} editing={vm.editing} only="inputs" />}
        <DraftCall name={name} view={view} />
        {vm.showAssetEdit && <RunsLine name={name} view={view} />}
      </section>
      {status}
    </>
  )
}

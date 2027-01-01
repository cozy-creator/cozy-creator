import { type ReactNode, useRef, useState } from "react"
import { createPortal } from "react-dom"
import { AsWritten, useRewriterSetting } from "../panels/common"
import { Icon } from "../ui/Icon"
import { useSignal } from "../ui/signal"
import { isAutoTool, lookupTool, resolveEnhancerMode } from "./autoRoute"
import type { CardViewModel } from "./cardViewModel"
import { useCanvasStore } from "./context"
import { fieldsOf, mainText } from "./controls"
import { useRewriting } from "./EnhancedPromptDrawer"
import { useFocusLayer } from "./FocusFrame"
import { type CallState, FullCall } from "./FullCall"
import { type CallRow, type CallSection, goesOnRow, rowsOf, sectionsOf } from "./callParts"
import { isLength } from "./inferredParams"
import { activeModelRows } from "./ModelConfig"
import { modelChoiceLabel } from "./ModelPicker"
import { nameKey } from "./names"
import { collectFocusReferences, type FocusReferenceItem, givesSound } from "./referenceColumn"
import { useClosesInPlace } from "./RenderOnNew"
import { toolName, valuesOf } from "./shown"
import type { NodeRecord } from "./state"

/** What a draft's call has beside its prompt: its model and what's put on that, what it goes on from, and its tool's parameters. */
function useDraftRows(name: string, view: NodeRecord, given: { chosen?: Readonly<Record<string, unknown>>; asWritten: boolean; hears: boolean; auto: boolean }): CallRow[] {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  const asset = view.asset!
  const tool = lookupTool(tools, asset.tool, asset.kind)
  const values = valuesOf(view)
  const seed = values.seed
  return [
    { name: "model", label: "Model", shown: tool ? toolName(tool) : (asset.tool ?? "None"), by: "person" },
    ...activeModelRows(store, name, view, tool).map((row, i): CallRow => ({ name: `model.${i}`, label: row.lora ? "LoRA" : "Checkpoint", shown: modelChoiceLabel(row.ref), by: "person" })),
    ...goesOnRow(store.goesOnFrom(name)).map((row): CallRow => ({ ...row, by: "person" })),
    ...rowsOf(fieldsOf(asset, tools), values, given),
    { name: "seed", label: "Seed", shown: typeof seed === "number" ? String(seed) : "A new one each time", ...(typeof seed === "number" ? { by: "person" as const } : {}) },
  ]
}

const LINED = ["model", "pickup", "first_frame", "last_frame"]

function Call({ name, view, chosen, asWritten = false, ...drawn }: { name: string; view: NodeRecord; chosen?: Readonly<Record<string, unknown>>; asWritten?: boolean; title: string; state?: CallState; prompt?: string; sections: readonly CallSection[]; note?: string; act?: (item: FocusReferenceItem) => ReactNode; tools?: ReactNode }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  const setting = useRewriterSetting()
  const refs = collectFocusReferences(store, name, view, tools, undefined, setting)
  const rows = useDraftRows(name, view, { chosen, asWritten, hears: givesSound(refs), auto: isAutoTool(view.asset?.tool) })
  // Shut, what stands nowhere else yet: what's set is on the sheet, a video's time in its line.
  const glance = rows.filter((row) => row.by !== "person" && !LINED.includes(row.name) && !isLength(row.name)).slice(0, 4)
  return <FullCall name={name} {...drawn} refs={refs} rows={rows} glance={glance} onKeep={(row) => void store.setField(name, row.name, row.keep)} />
}

/** The call of a draft whose words are written out for its model first. */
function RewrittenCall({ name, view, words, model }: { name: string; view: NodeRecord; words: string; model: string }) {
  const layer = useFocusLayer()
  const { off, entry, by, aside, rewrite, stale, presentation, note, omittedRefs, pinnedRefs, can, refresh, cancel, include, letGo } = useRewriting({ name, view, prompt: words, blurTick: layer?.left ?? 0 })
  const writing = presentation.phase === "enhancing" || presentation.phase === "queued"
  const state: CallState | undefined = writing
    ? { is: "writing", says: presentation.phase === "queued" ? "Waits for Qwen4" : "Qwen4 is writing it" }
    : !off && !aside && !rewrite && stale ? { is: "old", says: "Not sent: written anew at the render" } : undefined
  const prompt = off ? words : rewrite || stale
  const of = (ids: readonly string[], item: FocusReferenceItem) => ids.find((id) => nameKey(id) === nameKey(item.targetName) || nameKey(id).startsWith(`${nameKey(item.targetName)}.`))
  return (
    <Call
      name={name}
      view={view}
      title={`for ${model}${off ? ", as you wrote it" : by && !state ? `, written by ${by}` : ""}`}
      state={state}
      prompt={prompt || undefined}
      sections={sectionsOf(prompt)}
      note={note ?? presentation.bodyNote}
      chosen={off || !entry ? undefined : ((entry.inferred_params ?? {}) as Record<string, unknown>)}
      asWritten={off}
      act={(item) => {
        const [out, kept] = [of(omittedRefs, item), of(pinnedRefs, item)]
        if (!out && !kept) return null
        return (
          <button type="button" className="tb canvas-control" disabled={!can} title={out ? "Have it in the picture all the same" : "Leave it to the rewriter again"} onClick={() => (out ? include(out) : letGo(kept!))}>
            {out ? "Include" : "Included ×"}
          </button>
        )
      }}
      tools={
        <>
          {presentation.canRefresh && (
            <button type="button" className="tb canvas-control" onClick={refresh}>
              Write it anew
            </button>
          )}
          {presentation.canCancel && (
            <button type="button" className="tb canvas-control" onClick={cancel}>
              Cancel
            </button>
          )}
        </>
      }
    />
  )
}

/** Below a draft: all that its model will get, made of its words and of what's set (cl-1927). */
export function DraftCall({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  const setting = useRewriterSetting()
  const asset = view.asset
  if (!asset?.tool) return null
  const tool = lookupTool(tools, asset.tool, asset.kind)
  const main = mainText(fieldsOf(asset, tools))
  const said = main && valuesOf(view)[main.field]
  const words = typeof said === "string" ? said : ""
  const model = tool ? toolName(tool) : asset.tool
  if (main && tool && !isAutoTool(asset.tool) && !tool.no_enhance) return <RewrittenCall key={name} name={name} view={view} words={words} model={model} />
  if (isAutoTool(asset.tool) && resolveEnhancerMode(String(store.valueOf(name, "rewriter") ?? ""), setting) === "off") return <Call name={name} view={view} title="for the model that Auto chooses, as you wrote it" prompt={words || undefined} sections={sectionsOf(words)} note="Nothing is written yet." asWritten />
  if (isAutoTool(asset.tool)) return <Call name={name} view={view} title="for the model that Auto chooses" sections={[]} note="Auto chooses the model when it renders. The prompt and the values are written for that model then." />
  return <Call name={name} view={view} title={`for ${model}`} prompt={words || undefined} sections={sectionsOf(words)} note="Nothing is written yet." asWritten />
}

/** On a draft's sheet, below its words: what somebody set, each to be taken off again, and the way to set more. `children`: the controls. */
export function SetPills({ name, view, vm, model, children }: { name: string; view: NodeRecord; vm: CardViewModel; model: ReactNode; children: ReactNode }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  const layer = useFocusLayer()
  const wrap = useRef<HTMLDivElement>(null)
  const [open, setOpen] = useState(false)
  useClosesInPlace(open, (element) => Boolean(wrap.current?.contains(element)), () => setOpen(false))
  const setting = useRewriterSetting()
  if (!layer?.overlay || !view.asset || !vm.editing) return null
  const fields = fieldsOf(view.asset, tools)
  const own = String(store.valueOf(name, "rewriter") ?? "").trim()
  const skips = /^(off|raw|none)$/i.test(own)
  const off = resolveEnhancerMode(own, setting) === "off"
  const set = rowsOf(fields, valuesOf(view)).filter((row) => row.by === "person" && !LINED.includes(row.name) && !(isLength(row.name) && view.asset?.kind === "video"))
  const takeOff = (row: CallRow) => {
    const field = fields.find((held) => held.field === row.name)
    if (field?.type === "shape") store.unshape(name, row.name)
    else void store.setField(name, row.name, null)
  }
  /** Its lists open to where there's more room. */
  const room = () => {
    const held = wrap.current
    if (!held) return
    const { top, bottom } = held.getBoundingClientRect()
    const [above, below] = [top - 16, window.innerHeight - bottom - 16]
    held.toggleAttribute("data-down", below > above)
    held.style.setProperty("--room", `${Math.max(above, below)}px`)
  }
  return createPortal(
    <div ref={wrap} className="set-pills" role="group" aria-label="What you set" onPointerDownCapture={room} onFocusCapture={room}>
      <span className="set-pill model">{model}</span>
      {set.map((row) => (
        <span key={row.name} className="set-pill" data-set={row.name}>
          <button type="button" className="canvas-control" onClick={() => setOpen(true)}>
            <em>{row.label}</em>
            {row.shown}
          </button>
          <button type="button" className="canvas-control" aria-label={`${row.label}: leave it open`} title="Leave it open" onClick={() => takeOff(row)}>
            <Icon name="close" />
          </button>
        </span>
      ))}
      <button type="button" className="set-pill add canvas-control" aria-expanded={open} aria-haspopup="dialog" onClick={() => setOpen(!open)}>
        <Icon name="plus" />
        Set
      </button>
      {open && (
        <section className="fs-panel" role="dialog" aria-label="Set">
          {children}
          {!isAutoTool(view.asset.tool) && <AsWritten checked={off} fixed={off && !skips} onChange={(checked) => void store.setField(name, "rewriter", checked ? "off" : null)} />}
        </section>
      )}
    </div>,
    layer.overlay,
  )
}

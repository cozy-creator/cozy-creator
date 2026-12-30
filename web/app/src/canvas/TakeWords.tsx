import { type ReactNode, useEffect, useState } from "react"
import { Icon } from "../ui/Icon"
import { useSignal } from "../ui/signal"
import { buildPinSetupPatch, lookupTool } from "./autoRoute"
import { useCanvasStore } from "./context"
import { fieldsOf, mainText } from "./controls"
import { CopyPromptButton } from "./CopyPromptButton"
import { SaidWords } from "./SaidWords"
import { toolName, valuesOf, watched } from "./shown"
import type { NodeRecord } from "./state"
import { canHaveTakeDetails, extractTakeDetails } from "./takeDetailsData"
import { useNodeTake } from "./TakeDetails"
import { takeFacts } from "./takeFacts"
import "./TakeWords.css"

const Fact = ({ label, title, children }: { label: string; title?: string; children: ReactNode }) => (
  <div className="fs-row" data-fact={label}>
    <span>{label}</span>
    <span title={title}>{children}</span>
  </div>
)

/** Below a take, where its draft had its settings, and as high (cl-1927): its words as they were typed, in a line that opens, and what it
 *  was set to. Of one on its way, what it was asked with. */
export function TakeWords({ name, view, number }: { name: string; view: NodeRecord; number: number | undefined }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  const [open, setOpen] = useState(false)
  const [plan, setPlan] = useState(false)
  const coming = watched(view)
  const reads = !coming && canHaveTakeDetails(view.asset, number)
  const { data } = useNodeTake(store.projectId, store.servedName(name), number, reads)
  useEffect(() => {
    setOpen(false)
    setPlan(false)
  }, [name, number, coming?.id])
  if (!view.asset || (!coming && (!reads || data?.origin === "imported"))) return null
  const details = data ? extractTakeDetails(data, tools) : null
  const values = coming ? (store.sentFields(name, coming.id) ?? valuesOf(view)) : ((data?.fields ?? {}) as Record<string, unknown>)
  const tool = lookupTool(tools, (coming ? undefined : (data?.routed?.tool ?? data?.tool)) ?? view.asset.tool, view.asset.kind)
  const fields = tool ? fieldsOf({ ...view.asset, tool: tool.id }, tools) : []
  const said = values[mainText(fields)?.field ?? "prompt"]
  const words = typeof said === "string" ? said.trim() : ""
  const model = details?.model
  const facts = takeFacts(fields, values, (data?.inferred_params ?? {}) as Record<string, unknown>)
  return (
    <section className="fs-panel take-words" aria-label={coming ? "What it's asked with" : `Take ${number}`}>
      {/* On its way, the sheet above still says the words. */}
      {coming ? <b>Settings</b> : <div className="tw-prompt" data-open={open || undefined}>
        <b>Prompt</b>
        <p>{words ? <SaidWords name={name} words={words} /> : <span className="muted">{data ? "No words" : ""}</span>}</p>
        {words && (
          <>
            <CopyPromptButton text={words} label="prompt" />
            <button type="button" className="iconb" aria-expanded={open} aria-label={open ? "Show less of the prompt" : "Show the whole prompt"} title={open ? "Less" : "All of it"} onClick={() => setOpen(!open)}>
              <Icon name="down" />
            </button>
          </>
        )}
      </div>}
      <div className="fs-rows">
        <Fact label="Model" title={model?.toolId}>
          {model?.toolLabel ?? (tool ? toolName(tool) : "")}
          {model?.routedViaAuto && <span className="muted"> chosen by Auto</span>}
          {[...(model?.checkpoint ? [model.checkpoint] : []), ...(model?.extraModels ?? [])].map((one) => (
            <span key={one.ref} className="muted" title={one.ref}>
              {" · "}
              {one.label}
            </span>
          ))}
          {details?.routed && (
            <button type="button" className="tb" title="Sets this box to the model, checkpoint and LoRAs that Auto chose" onClick={() => store.pinAutoSetup(name, buildPinSetupPatch(details.routed!, tools))}>
              Keep it
            </button>
          )}
        </Fact>
        {facts.map(({ key, label, value }) => (
          <Fact key={key} label={label}>
            {value}
          </Fact>
        ))}
        {details?.loras.map((lora) => (
          <Fact key={lora.ref} label="LoRA" title={lora.ref}>
            {lora.label}
            {lora.strength !== undefined && <span className="muted"> · {lora.strength}</span>}
          </Fact>
        ))}
        {details?.seed != null && <Fact label="Seed">{details.seed}</Fact>}
        {details && details.omittedReferences.length > 0 && <Fact label="References not used">{details.omittedReferences.join(", ")}</Fact>}
        {details?.negativePrompt && <Fact label="Without" title={details.negativePrompt}>{details.negativePrompt}</Fact>}
      </div>
      {details?.enhancedPrompt && (
        <div className="tw-plan">
          <button type="button" aria-expanded={plan} onClick={() => setPlan(!plan)}>
            <Icon name="forward" />
            Enhanced prompt
            {details.enhancedPrompt.rewriterLabel && <span className="muted">{details.enhancedPrompt.rewriterLabel}</span>}
          </button>
          {plan && <p>{details.enhancedPrompt.text}</p>}
        </div>
      )}
    </section>
  )
}

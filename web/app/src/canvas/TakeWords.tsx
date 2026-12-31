import { useQuery } from "@tanstack/react-query"
import { type ReactNode, useEffect, useState } from "react"
import type { NodeTakeSnapshot } from "../api/client"
import { runFullQuery } from "../api/queries"
import { useConnection } from "../app/Connection"
import { Icon } from "../ui/Icon"
import { useSignal } from "../ui/signal"
import { buildPinSetupPatch, lookupTool } from "./autoRoute"
import { useCanvasStore } from "./context"
import { fieldsOf, mainText } from "./controls"
import { CopyPromptButton } from "./CopyPromptButton"
import { SaidWords } from "./SaidWords"
import { toolName, valuesOf, watched } from "./shown"
import { glimpseOf, type NodeRecord } from "./state"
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

/** What the take in view was made with, or one on its way is asked with: nothing until that's read, never another take's or the box's. */
function useMadeWith(name: string, view: NodeRecord, number: number | undefined) {
  const store = useCanvasStore()
  const { client } = useConnection()
  const coming = watched(view)
  const reads = !coming && canHaveTakeDetails(view.asset, number)
  const take = useNodeTake(store.projectId, store.servedName(name), number, reads)
  const sent = coming && store.sentTake(name, coming.id)
  // Asked elsewhere, or before the page was loaded again: its run knows. One that has none yet is made of what the box says.
  const run = coming && !sent ? coming.run : undefined
  const asked = useQuery({ ...runFullQuery(client, store.projectId ?? "", run ?? 0, 0), enabled: Boolean(store.projectId && run !== undefined) })
  if (!coming) return { coming, read: reads, failed: take.isError || take.data === null, made: take.isPlaceholderData ? undefined : (take.data ?? undefined) }
  const request = asked.data?.request ?? undefined
  const made: Pick<NodeTakeSnapshot, "tool" | "fields"> | undefined =
    sent ? { tool: sent.tool ?? undefined, fields: { ...sent.fields } }
    : run === undefined ? { tool: view.asset?.tool ?? undefined, fields: valuesOf(view) }
    : request && { tool: request.target, fields: request.input }
  return { coming, read: true, failed: asked.isError, made: made as NodeTakeSnapshot | undefined }
}

/** Below a take, where its draft had its settings, and as high (cl-1927): its words as they were typed, in a line that opens, and what it
 *  was set to. Of one on its way, whose sheet still says the words, what it was asked with. */
export function TakeWords({ name, view, number, line }: { name: string; view: NodeRecord; number: number | undefined; /** Where a video's player has its bar. */ line?: ReactNode }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  const [open, setOpen] = useState<"words" | "plan">()
  const { coming, read, failed, made } = useMadeWith(name, view, number)
  useEffect(() => setOpen(undefined), [name, number, coming?.id])
  if (!view.asset) return null
  if (!read || made?.origin === "imported") return line ? <section className="fs-panel take-asked" aria-label="Player">{line}</section> : null
  const details = made ? extractTakeDetails(made, tools) : null
  const values = (made?.fields ?? {}) as Record<string, unknown>
  const tool = made && lookupTool(tools, made.routed?.tool ?? made.tool, view.asset.kind)
  const fields = tool ? fieldsOf({ ...view.asset, tool: tool.id }, tools) : []
  const said = values[mainText(fields)?.field ?? "prompt"]
  const words = typeof said === "string" ? said.trim() : ""
  const model = details?.model
  const facts = made ? takeFacts(fields, values, (made.inferred_params ?? {}) as Record<string, unknown>) : []
  const opens = (part: "words" | "plan") => () => setOpen(open === part ? undefined : part)
  return (
    <section className="fs-panel take-asked" aria-label={coming ? "What it's asked with" : `Take ${number}`}>
      {line}
      {coming && !(line && (glimpseOf(view) || view.run?.progress?.preview)) ? (
        <b>Settings</b>
      ) : (
        <div className="tw-prompt" data-open={open === "words" || undefined}>
          <b>Prompt</b>
          <p>{words ? <SaidWords name={name} words={words} /> : <span className="muted">{made ? "No words" : ""}</span>}</p>
          {words && (
            <>
              <CopyPromptButton text={words} label="prompt" />
              <button type="button" className="iconb" aria-expanded={open === "words"} aria-label={open === "words" ? "Show less of the prompt" : "Show the whole prompt"} title={open === "words" ? "Less" : "All of it"} onClick={opens("words")}>
                <Icon name="down" />
              </button>
            </>
          )}
        </div>
      )}
      {failed && !made && <p className="muted">What it was made with couldn't be read.</p>}
      {made && (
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
          {details?.seed != null && (open === "words" || !line) && <Fact label="Seed">{details.seed}</Fact>}
          {details && details.omittedReferences.length > 0 && <Fact label="References not used">{details.omittedReferences.join(", ")}</Fact>}
          {details?.negativePrompt && (
            <div className="fs-row" data-fact="Without">
              <span>Without</span>
              <span title={details.negativePrompt}>{details.negativePrompt}</span>
              <CopyPromptButton text={details.negativePrompt} label="negative prompt" />
            </div>
          )}
        </div>
      )}
      {details?.routed?.better && (
        <p className="muted tw-better" title={details.routed.better.rationale ?? undefined}>
          {details.routed.better.line}
        </p>
      )}
      {!coming && details?.enhancedPrompt && (
        <div className="tw-plan">
          <div>
            <button type="button" aria-expanded={open === "plan"} onClick={opens("plan")}>
              <Icon name="forward" />
              Enhanced prompt
              {details.enhancedPrompt.rewriterLabel && <span className="muted">{details.enhancedPrompt.rewriterLabel}</span>}
            </button>
            <CopyPromptButton text={details.enhancedPrompt.text} label="enhanced prompt" />
          </div>
          {open === "plan" && <p>{details.enhancedPrompt.text}</p>}
        </div>
      )}
    </section>
  )
}

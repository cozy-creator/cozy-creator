import { useQuery } from "@tanstack/react-query"
import type { ReactNode } from "react"
import type { NodeTakeSnapshot } from "../api/client"
import { runFullQuery } from "../api/queries"
import { useConnection } from "../app/Connection"
import { useSignal } from "../ui/signal"
import { buildPinSetupPatch, lookupTool } from "./autoRoute"
import { useCanvasStore } from "./context"
import { fieldsOf, mainText } from "./controls"
import { CopyPromptButton } from "./CopyPromptButton"
import { FullCall } from "./FullCall"
import { askedIn, type CallRow, goesOnRow, rowsOf, sectionsOf } from "./callParts"
import { isLength } from "./inferredParams"
import { collectFocusReferences, givesSound } from "./referenceColumn"
import { SaidWords } from "./SaidWords"
import { toolName, valuesOf, watched } from "./shown"
import { glimpseOf, type NodeRecord } from "./state"
import { canHaveTakeDetails, extractTakeDetails } from "./takeDetailsData"
import { useNodeTake } from "./TakeDetails"
import "./TakeWords.css"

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

/** Below a take, where its draft had what it's made with (cl-1927): its words as they were typed, in a line that opens, and the whole of what
 *  its model got. Of one on its way, whose sheet still says the words, what it's asked with. */
export function TakeWords({ name, view, number, line }: { name: string; view: NodeRecord; number: number | undefined; /** Where a video's player has its bar. */ line?: ReactNode }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  const open = useSignal(store.callOpen)
  const { coming, read, failed, made } = useMadeWith(name, view, number)
  if (!view.asset) return null
  if (!read || made?.origin === "imported") return line ? <section className="fs-panel take-asked" aria-label="Player">{line}</section> : null
  const details = made ? extractTakeDetails(made, tools) : null
  const values = (made?.fields ?? {}) as Record<string, unknown>
  const tool = made && lookupTool(tools, made.routed?.tool ?? made.tool, view.asset.kind)
  const fields = tool ? fieldsOf({ ...view.asset, tool: tool.id }, tools) : []
  const main = mainText(fields)?.field ?? "prompt"
  const said = values[main]
  const asked = askedIn(made?.request, main)
  const words = typeof said === "string" ? said.trim() : ""
  const prompt = made?.prompt_read ?? asked.prompt ?? details?.enhancedPrompt?.text ?? words
  const model = details?.model
  const called = model?.toolLabel ?? (tool ? toolName(tool) : "")
  // Asked by the command line, it's beside what the box says.
  const pickup = values.pickup ?? made?.pickup
  const seed = made?.seed ?? details?.seed
  const refs = made ? collectFocusReferences(store, name, view, tools, { origin: made.origin, tool: tool?.id ?? made.tool, fields: made.fields ?? null, omittedReferences: made.omitted_references ?? null }, "off") : []
  const rows: CallRow[] = made
    ? [
        { name: "model", label: "Model", shown: details?.routed ? `${called}, chosen by Auto` : called },
        ...[...(model?.checkpoint ? [model.checkpoint] : []), ...(model?.extraModels ?? [])].map((one, i) => ({ name: `model.${i}`, label: "Checkpoint", shown: one.label })),
        ...(details?.loras ?? []).map((lora, i) => ({ name: `lora.${i}`, label: "LoRA", shown: lora.strength === undefined ? lora.label : `${lora.label}, ${lora.strength}` })),
        ...goesOnRow(pickup ? store.goesOnFrom(name, pickup) : null),
        ...rowsOf(fields, { ...values, pickup }, { chosen: made.request ? asked.settings : ((made.inferred_params ?? {}) as Record<string, unknown>), sent: asked.settings, hears: givesSound(refs) }),
        ...(seed != null ? [{ name: "seed", label: "Seed", shown: String(seed) }] : []),
      ]
    : []
  // Shut, what isn't in its head or in the player's line.
  const glance = rows.filter((row) => !/^(model|lora|pickup|first_frame|last_frame)/.test(row.name) && !(line && isLength(row.name)))
  return (
    <section className="fs-panel take-asked" aria-label={coming ? "What it's asked with" : `Take ${number}`}>
      {line}
      {!(coming && !(line && (glimpseOf(view) || view.run?.progress?.preview))) && (
        <div className="tw-prompt" data-open={(open && words) || undefined}>
          <b>Prompt</b>
          <p>{words ? <SaidWords name={name} words={words} /> : <span className="muted">{made ? "No words" : ""}</span>}</p>
          {words && <CopyPromptButton text={words} label="prompt" />}
        </div>
      )}
      {failed && !made && <p className="muted">What it was made with couldn't be read.</p>}
      {(made || (open && !failed)) && (
        <FullCall
          name={name}
          title={!made ? "" : coming ? `for ${called}` : `as ${called} got it`}
          prompt={prompt || undefined}
          sections={[...sectionsOf(prompt), ...(details?.negativePrompt ? [{ heading: "Without", text: details.negativePrompt, copies: true }] : [])]}
          refs={refs}
          rows={rows}
          glance={glance.slice(0, line ? 2 : 4)}
          tools={
            details?.routed && (
              <button type="button" className="tb canvas-control" title="Sets this box to the model, checkpoint and LoRAs that Auto chose" onClick={() => store.pinAutoSetup(name, buildPinSetupPatch(details.routed!, tools))}>
                Keep the model
              </button>
            )
          }
        />
      )}
      {details?.routed?.better && (
        <p className="muted tw-better" title={details.routed.better.rationale ?? undefined}>
          {details.routed.better.line}
        </p>
      )}
    </section>
  )
}

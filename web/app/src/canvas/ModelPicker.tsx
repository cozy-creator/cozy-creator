import { useQuery } from "@tanstack/react-query"
import { m, useIsPresent } from "framer-motion"
import { useDeferredValue, useEffect, useLayoutEffect, useRef, useState } from "react"
import type { FoundModel, ModelDetail, Tool, ToolModel, ToolRewriter } from "../api/calcifer"
import { useConnection } from "../app/Connection"
import { Icon } from "../ui/Icon"
import { PAGE_TRANSITION, POPOVER_TRANSITION } from "../ui/motion"
import { NSFW, isNsfw, useShowNsfw } from "../ui/Tags"
import { useSignal } from "../ui/signal"
import { useCanvasStore, useElement } from "./context"
import { FACE_IDENTITY_UI_ENABLED } from "./faceIdentity"
import {
  DEFAULT_REWRITER_LABEL,
  type EnhancementChoice,
  resolveEnhancementChoice,
  rewriterDisplayLabel,
} from "./rewrite"
import { rewriteStore } from "./rewriteStore"
import { added, appended, promptOf } from "./triggers"
import "./ModelPicker.css"

type Entry = Record<string, unknown>
type Kind = "weights" | "lora"
/** One choice the picker offers: `slot` is its key in a box's `models`, `param` the parameter it fills. */
export type PickerSlot = ToolModel & { param: string }
type PickerModel = FoundModel & { description?: string | null }
const entryOf = (value: unknown): Entry => typeof value === "object" && value !== null && !Array.isArray(value) ? value as Entry : {}
const adaptersOf = (value: unknown): unknown[] => Array.isArray(value) ? value : []
const identityOf = (ref: string) => ref.split("@")[0]
const SPELLED = new Map([["lora", "LoRA"], ["vae", "VAE"], ["controlnet", "ControlNet"], ["ip", "IP"]])
const title = (value: string) =>
  value
    .replace(/(^|[-_])(v?\d{1,2})[-_](\d{1,2})(?=$|[-_])/gi, "$1$2.$3")
    .split(/[-_]+/)
    .filter(Boolean)
    .map((part) => SPELLED.get(part.toLowerCase()) ?? (!/[aeiou]/i.test(part) ? part.toUpperCase() : part[0].toUpperCase() + part.slice(1)))
    .join(" ")
    .replace(/\bIP Adapter\b/g, "IP-Adapter")
const FACE_MODEL_SLOTS = new Set(["face_detector", "face_embedder", "face_swapper"])
const PRIMARY_SLOT_PARAMS = new Set(["model", "checkpoint", "base", "base_model", "unet", "dit", "transformer", "full", "turbo_lora"])
const isFaceModelSlot = (slot: PickerSlot) => FACE_MODEL_SLOTS.has(slot.param)
export function visibleSlotsOf(tool: Tool | undefined): PickerSlot[] {
  return slotsOf(tool).filter((slot) => FACE_IDENTITY_UI_ENABLED || !isFaceModelSlot(slot))
}
const isPrimarySlot = (slot: PickerSlot, models: Entry) => {
  if (PRIMARY_SLOT_PARAMS.has(slot.param)) return true
  const held = entryOf(models[slot.slot])
  return typeof held.ref === "string" || adaptersOf(held.lora).length > 0
}
const SLOT_ORDER = [
  "model",
  "full",
  "turbo_lora",
  "text_encoder",
  "upsampler",
  "edit_upsampler",
  "expander_t2i",
  "expander_i2i",
  "drafter",
  "vae",
  "vae_decoder",
  "vae_encoder",
]
// Owner decision (2026-12-11, Paul): show human-readable slot labels instead of raw internal slot names.
const slotName = (slot: PickerSlot, _qwen: boolean, slots: PickerSlot[]) => {
  const param = slot.param
  const hasFull = slots.some((held) => held.param === "full")
  const hasEditUpsampler = slots.some((held) => held.param === "edit_upsampler")
  const friendly = (() => {
    switch (param) {
      case "model":
      case "base_model": return hasFull ? "Fast model" : "Model"
      case "full": return "Full model"
      case "turbo_lora": return "Speed-up LoRA"
      case "text_encoder": return "Text encoder"
      case "upsampler": return hasEditUpsampler ? "Prompt helper (Text-to-Image)" : "Prompt helper"
      case "edit_upsampler": return "Prompt helper (Image Edit)"
      case "expander_t2i": return "Prompt helper (Text-to-Image)"
      case "expander_i2i": return "Prompt helper (Image Edit)"
      case "drafter": return "Draft helper"
      case "vae": return "VAE"
      case "vae_decoder": return "VAE decoder"
      case "vae_encoder": return "VAE encoder"
      default: return title(param)
    }
  })()
  return slots.filter((held) => held.param === param).length > 1
    ? `${friendly} (${title(slot.slot.split(".models.")[0])})`
    : friendly
}
const modelName = (ref: string) => title(identityOf(ref).split("/").filter(Boolean).at(-1)?.replace(/\.safetensors$/, "") ?? ref)
export const modelChoiceLabel = (ref: string) => {
  const parts = identityOf(ref).split("/").filter(Boolean)
  const owner = parts.length > 1 ? parts.at(-2) : undefined
  return owner ? `${owner} / ${modelName(ref)}` : modelName(ref)
}
const descriptionOf = (model: PickerModel) => model.description?.trim().replace(/\s+/g, " ") ?? ""
/** What a tool's models and LoRAs are set by, the one list every model control reads: each slot it declares, and its child calls'
 *  slots of one parameter and one default as one (H3's segments each take `base_model`: one Base Model). A parameter only one of them
 *  fills is written by its name, which the binder takes to each call's slot of it (choices.rs `slots`); else by its path. */
export function slotsOf(tool: Tool | undefined): PickerSlot[] {
  const declared = tool?.models?.length ? tool.models : tool?.model ? [{ ...tool.model, kind: tool.model.kind ?? "base" }] : []
  const merged = new Map<string, PickerSlot>()
  for (const slot of declared) {
    const param = slot.slot.split(".models.").at(-1) ?? slot.slot
    if (!merged.has(`${param} ${slot.default ?? ""}`)) merged.set(`${param} ${slot.default ?? ""}`, { ...slot, param })
  }
  const slots = [...merged.values()]
  return slots.map((slot) => slots.filter((other) => other.param === slot.param).length === 1 ? { ...slot, slot: slot.param } : slot)
}
// By the Hub's family label and role, as the Hub lists them: a model slot, base or component, takes a model of its default's family.
const compatible = (model: FoundModel | ModelDetail | undefined, family: string | null | undefined, kind: Kind | undefined) => Boolean(kind && family && model?.family === family && model?.role === (kind === "lora" ? "lora" : "model"))
// A slot for one part of a model takes the models of its family the Hub tags as that part, and every other slot none of them.
const PARTS = new Map([["text_encoder", "text-encoder"], ["vae", "vae"]])
const tagsOf = (model: FoundModel | ModelDetail | undefined) => model?.tags?.map((tag) => tag.toLowerCase().replace(/_/g, "-")) ?? []
const partFits = (model: FoundModel | ModelDetail | undefined, slot: PickerSlot) => {
  const part = PARTS.get(slot.param)
  return part ? tagsOf(model).includes(part) : !tagsOf(model).some((tag) => [...PARTS.values()].includes(tag))
}
// A slot takes LoRAs of its family, and a VAE takes none.
const takesLoras = (slot: PickerSlot) => Boolean(slot.family) && slot.param !== "vae"
const adapterFits = (model: FoundModel | ModelDetail, slot: PickerSlot) => {
  if (!compatible(model, slot.family, "lora") || identityOf(model.model) === "alibaba-pai/qwen-image-2.1-fun-acc") return false
  return takesLoras(slot) && partFits(model, slot)
}
export const fitsSlot = (model: FoundModel | ModelDetail | undefined, ref: string, slot: PickerSlot, kind: Kind | undefined, funAcc: boolean) => {
  if (funAcc && slot.slot === "model" && identityOf(ref) === "qwen/qwen-image-2.1-turbo") return false
  if (ref === slot.default) return true
  return compatible(model, slot.family, kind) && partFits(model, slot)
}

/** One modal edits every model slot without changing the node's tool or creating work. */
export function ModelPicker({ name, onClose }: { name: string; onClose(): void }) {
  const { bridge, privateViewEpoch, signedOut } = useConnection()
  const store = useCanvasStore()
  const view = useElement(name)
  const tools = useSignal(store.tools)
  const dialog = useRef<HTMLDivElement>(null)
  const close = useRef(onClose)
  close.current = onClose
  const [showNsfw] = useShowNsfw()
  const tool = tools.get(view?.asset?.tool ?? "")
  const qwen = tool?.package.split("/").at(-1) === "qwen-image-2"
  const funAcc = Boolean(qwen && slotsOf(tool).some((slot) => slot.slot === "turbo_lora" && (slot.class?.split(".").at(-1) === "FunAccLoRA" || identityOf(slot.default ?? "") === "alibaba-pai/qwen-image-2.1-fun-acc")))
  const imageEdit = store.mentionedPictures(name).length > 0
  const helper = imageEdit ? "expander_i2i" : "expander_t2i"
  const slots = visibleSlotsOf(tool).filter(
    (slot) => !qwen || (slot.slot !== "expander_t2i" && slot.slot !== "expander_i2i") || slot.slot === helper,
  )
  const order = qwen ? [helper, "model", "text_encoder", "vae", "turbo_lora"] : SLOT_ORDER
  const at = (slot: PickerSlot) => {
    const idx = order.indexOf(slot.param)
    return idx >= 0 ? idx : order.length
  }
  slots.sort((a, b) => at(a) - at(b))
  const currentModels = entryOf(store.valueOf(name, "models"))
  const primarySlots = slots.filter((slot) => isPrimarySlot(slot, currentModels))
  const visiblePrimary = primarySlots.length ? primarySlots : slots
  const advancedSlots = slots.filter((slot) => !visiblePrimary.includes(slot))
  const legacy = adaptersOf(store.valueOf(name, "lora"))
  const nativeRewriter = tool?.native_rewriter ?? null
  const rewriterField = store.valueOf(name, "rewriter")
  const singlePrimary = visiblePrimary.length === 1 && legacy.length === 0 && !nativeRewriter ? visiblePrimary[0] : null
  const [page, setPage] = useState<string | null>(() => singlePrimary?.slot ?? null)
  const [showAdvanced, setShowAdvanced] = useState(false)
  const slideDir = useRef<1 | -1>(1)
  const openPage = (next: string | null) => {
    slideDir.current = next === null ? -1 : 1
    setPage(next)
  }
  const active = slots.find((slot) => slot.slot === page)
  useEffect(() => {
    const project = store.projectId
    const epoch = project ? bridge.projectEpoch(project) : 0
    const unwatch = privateViewEpoch.subscribe(() => {
      if (project && bridge.projectEpoch(project) !== epoch) close.current()
    })
    const unsign = signedOut.subscribe(() => { if (signedOut.get()) close.current() })
    if (signedOut.get()) close.current()
    return () => { unwatch(); unsign() }
  }, [store, bridge, privateViewEpoch, signedOut])
  // Under the tool, or in Focus in front of the picture (Paul 11-15): Esc closes it, and so does a press that begins outside it (Paul 11-12:
  // a press from inside let go outside dismisses nothing). Models & LoRAs itself toggles it.
  const isPresent = useIsPresent()
  useEffect(() => {
    if (!isPresent) return
    const previous = document.activeElement instanceof HTMLElement ? document.activeElement : null
    const key = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return
      event.preventDefault()
      event.stopPropagation()
      close.current()
    }
    const away = (event: PointerEvent) => {
      const target = event.target as Element | null
      if (!target || dialog.current?.contains(target) || target.closest(".image-models, .name-menu")) return
      // The press that closes the picker does only that: its click doesn't also act on what's under it (Focus's background closes Focus).
      const swallow = (click: Event) => { click.stopPropagation(); click.preventDefault() }
      window.addEventListener("click", swallow, { capture: true, once: true })
      window.addEventListener("pointerup", () => setTimeout(() => window.removeEventListener("click", swallow, { capture: true })), { capture: true, once: true })
      close.current()
    }
    window.addEventListener("keydown", key, true)
    window.addEventListener("pointerdown", away, true)
    const first = dialog.current?.querySelector<HTMLInputElement>("input[type=search]") ?? dialog.current
    first?.focus()
    return () => {
      window.removeEventListener("keydown", key, true)
      window.removeEventListener("pointerdown", away, true)
      if (previous?.isConnected && dialog.current?.contains(document.activeElement)) previous.focus()
    }
  }, [isPresent])
  useEffect(() => {
    if (!isPresent) return
    const first = page ? dialog.current?.querySelector<HTMLInputElement>("input[type=search]") : dialog.current?.querySelector<HTMLButtonElement>("button[data-model-slot]")
    const focus = first ?? dialog.current
    focus?.focus()
  }, [page, isPresent])
  useEffect(() => {
    if (page && page !== "__legacy" && !(page === "__rewriter" && nativeRewriter) && !active) openPage(null)
  }, [page, active, nativeRewriter])
  // In Focus it rises over the picture from its button: as tall as the picture's room above the button, never off the screen.
  useLayoutEffect(() => {
    const element = dialog.current
    const card = element?.closest(".focus-card")
    const viewer = card?.querySelector(".focus-viewer")
    const controls = element?.parentElement
    if (!element || !viewer || !controls) return
    const fit = () => {
      const room = controls.getBoundingClientRect().top - Math.max(viewer.getBoundingClientRect().top, 0) - 16
      element.style.maxHeight = `${Math.max(240, Math.min(640, room))}px`
    }
    fit()
    const watch = new ResizeObserver(fit)
    watch.observe(viewer)
    return () => watch.disconnect()
  }, [])
  useEffect(() => { if (!view?.asset) close.current() }, [view?.asset])
  if (!view?.asset) return null
  return (
      <m.div
        ref={dialog}
        className="model-picker canvas-control"
        role="dialog"
        aria-label="Models and LoRAs"
        tabIndex={-1}
        initial={{ opacity: 0, y: 8, scale: 0.98 }}
        animate={{ opacity: 1, y: 0, scale: 1 }}
        exit={{ opacity: 0, y: 6, scale: 0.98 }}
        transition={POPOVER_TRANSITION}
        style={{ pointerEvents: isPresent ? undefined : "none" }}
        onKeyDown={(event) => event.stopPropagation()}
        onPointerDown={(event) => event.stopPropagation()}
        onClick={(event) => event.stopPropagation()}
      >
        <header className="model-picker-head">
          {page && !(singlePrimary && page === singlePrimary.slot && !advancedSlots.length) && (
            <button type="button" className="iconb model-picker-back" aria-label="Back to model slots" title="Back" onClick={() => openPage(null)}>
              <Icon name="back" />
            </button>
          )}
          <div className="model-picker-title"><h2>{active ? slotName(active, qwen, slots) : page === "__rewriter" ? "Prompt helper" : page === "__legacy" ? "Existing LoRAs" : "Models & LoRAs"}</h2></div>
          <button type="button" className="iconb" aria-label="Close model picker" title="Close" onClick={onClose}><Icon name="close" /></button>
        </header>
        <div className="model-picker-body">
          <m.div
            key={page ?? "__list"}
            className="model-picker-page"
            initial={page === null && slideDir.current === 1 ? false : { opacity: 0, x: slideDir.current * 14 }}
            animate={{ opacity: 1, x: 0 }}
            transition={PAGE_TRANSITION}
          >
            {!page && <>
              {!slots.length && !nativeRewriter && <p className="muted">No model settings for this tool.</p>}
              <ul className="model-picker-slots">
                {visiblePrimary.map((slot) => (
                  <li key={slot.slot}>
                    <button type="button" data-model-slot={slot.slot} onClick={() => openPage(slot.slot)}>
                      <span>{slotName(slot, qwen, slots)}</span>
                      <Icon name="forward" />
                    </button>
                  </li>
                ))}
                {nativeRewriter && (
                  <li>
                    <button type="button" data-model-slot="__rewriter" onClick={() => openPage("__rewriter")}>
                      <span className="model-picker-slot-label">
                        <span>Prompt helper</span>
                        <small>{rewriterDisplayLabel(rewriterField, tool)}</small>
                      </span>
                      <Icon name="forward" />
                    </button>
                  </li>
                )}
                {slots.length !== 1 && legacy.length > 0 && (
                  <li>
                    <button type="button" onClick={() => openPage("__legacy")}>
                      <span>Existing LoRAs</span>
                      <Icon name="forward" />
                    </button>
                  </li>
                )}
              </ul>
              {advancedSlots.length > 0 && (
                <div className="model-picker-advanced">
                  <button
                    type="button"
                    className="model-picker-advanced-toggle"
                    aria-expanded={showAdvanced}
                    onClick={() => setShowAdvanced((was) => !was)}
                  >
                    <span>More components ({advancedSlots.length})</span>
                    <span className="model-picker-advanced-chevron" aria-hidden="true">
                      <Icon name="forward" />
                    </span>
                  </button>
                  {showAdvanced && (
                    <ul className="model-picker-slots">
                      {advancedSlots.map((slot) => (
                        <li key={slot.slot}>
                          <button type="button" data-model-slot={slot.slot} onClick={() => openPage(slot.slot)}>
                            <span>{slotName(slot, qwen, slots)}</span>
                            <Icon name="forward" />
                          </button>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              )}
            </>}
            {active && (
              <>
                <Slot key={active.slot} name={name} slot={active} funAcc={funAcc} showNsfw={showNsfw} legacy={slots.length === 1 ? legacy : []} />
                {singlePrimary && active.slot === singlePrimary.slot && advancedSlots.length > 0 && (
                  <div className="model-picker-advanced">
                    <button
                      type="button"
                      className="model-picker-advanced-toggle"
                      onClick={() => {
                        setShowAdvanced(true)
                        openPage(null)
                      }}
                    >
                      <span>More components ({advancedSlots.length})</span>
                      <Icon name="forward" />
                    </button>
                  </div>
                )}
              </>
            )}
            {page === "__rewriter" && nativeRewriter && (
              <RewriterSlot
                name={name}
                nativeRewriter={nativeRewriter}
                choice={resolveEnhancementChoice(rewriterField, tool)}
              />
            )}
            {page === "__legacy" && <section className="model-picker-slot">
              <AdapterList name={name} slot={null} families={slots.flatMap((slot) => slot.family ? [slot.family] : [])} adapters={legacy} />
            </section>}
          </m.div>
        </div>
      </m.div>
  )
}

/** Another key of `models` naming the same slot: a merged parameter's segment paths, or a path's parameter (choices.rs `slots`). */
const covers = (key: string, slot: PickerSlot) => key !== slot.slot && (slot.slot === slot.param ? key.endsWith(`.models.${slot.param}`) : key === slot.param)

/** `ref` as `slot`'s one model: what the picker and a dropped checkpoint both do. */
export const chooseModel = (store: ReturnType<typeof useCanvasStore>, name: string, slot: PickerSlot, ref: string) => changeSlot(store, name, slot, (held) => ({ ...held, ref }))

/** A slot holds one model (Paul, 11-12): writing it drops any model another key holds for the same slot; LoRAs stay. */
function changeSlot(store: ReturnType<typeof useCanvasStore>, name: string, slot: PickerSlot, change: (held: Entry) => Entry, also: Entry = {}) {
  const models = { ...entryOf(store.valueOf(name, "models")) }
  const kept = (entry: Entry) => Object.fromEntries(Object.entries(entry).filter(([, value]) => value !== undefined && value !== null && !(Array.isArray(value) && !value.length)))
  const next = kept(change(entryOf(models[slot.slot])))
  if (Object.keys(next).length) models[slot.slot] = next
  else delete models[slot.slot]
  for (const key of Object.keys(models).filter((key) => covers(key, slot))) {
    const { ref: _, ...rest } = entryOf(models[key])
    if (Object.keys(kept(rest)).length) models[key] = kept(rest)
    else delete models[key]
  }
  store.putOn(name, { models: Object.keys(models).length ? models : null, ...also })
}

/** Box `name`'s prompt with the `triggers` it doesn't say yet after it, each whole (cl-968, cl-971), as fields to write; none when it says them. */
export function withTriggers(store: ReturnType<typeof useCanvasStore>, name: string, triggers: string[]): Entry {
  const field = promptOf(store.tools.get().get(store.get(name)?.asset?.tool ?? ""))
  const said = field ? store.valueOf(name, field) : undefined
  const text = field && appended(typeof said === "string" ? said : "", triggers)
  return field && text ? { [field]: text } : {}
}

function Slot({ name, slot, funAcc, showNsfw, legacy }: { name: string; slot: PickerSlot; funAcc: boolean; showNsfw: boolean; legacy: unknown[] }) {
  const store = useCanvasStore()
  const { client } = useConnection()
  useElement(name)
  const held = entryOf(entryOf(store.valueOf(name, "models"))[slot.slot])
  const selected = typeof held.ref === "string" ? held.ref : ""
  const malformed = held.ref != null && typeof held.ref !== "string"
  const { data: defaultModel } = useQuery({
    queryKey: ["model", identityOf(slot.default ?? "")],
    queryFn: ({ signal }) => client.model(identityOf(slot.default ?? ""), signal),
    enabled: Boolean(slot.default) && (!slot.kind || !showNsfw), staleTime: 60_000, retry: false,
  })
  const kind: Kind | undefined = slot.kind === "lora" ? "lora" : slot.kind === "base" ? "weights" : defaultModel?.kind === "weights" || defaultModel?.kind === "lora" ? defaultModel.kind : undefined
  const [typed, setTyped] = useState("")
  const q = useDeferredValue(typed.trim())
  const [limit, setLimit] = useState(50)
  const [tab, setTab] = useState<"models" | "loras">("models")
  const role = kind === "lora" || tab === "loras" ? "lora" : "model"
  // The tab on screen asks the Hub only when it can list something: a slot with no family lists its default alone, and one that takes
  // no LoRAs has none to find.
  const asks = Boolean(slot.family) && (tab === "models" || takesLoras(slot))
  const { data, error, isPending, isPlaceholderData } = useQuery({
    queryKey: ["models", "picker", slot.family, role, q, limit, showNsfw],
    queryFn: ({ signal }) => client.models(q, limit, signal, { family: slot.family ?? undefined, role, noTag: showNsfw ? undefined : NSFW }),
    enabled: asks,
    staleTime: 60_000,
    placeholderData: (previousData, previousQuery) =>
      previousQuery?.queryKey[2] === slot.family && previousQuery?.queryKey[3] === role ? previousData : undefined,
  })
  const found: PickerModel[] = data?.models.filter((model) => model.family === slot.family && (showNsfw || !isNsfw(model.tags))) ?? []
  const listed = found.find((model) => model.model === identityOf(selected))
  const { data: detail, isPending: checking } = useQuery({
    queryKey: ["model", identityOf(selected)],
    queryFn: ({ signal }) => client.model(identityOf(selected), signal),
    enabled: Boolean(selected && !listed), staleTime: 60_000, retry: false,
  })
  const selectedValid = fitsSlot(listed ?? detail, selected, slot, kind, funAcc)
  const selectionState = selectedValid ? "" : checking && !listed ? " (checking compatibility)" : !(listed ?? detail) ? " (compatibility unavailable)" : " (incompatible)"
  const alternatives = found.filter((model) => fitsSlot(model, model.model, slot, kind, funAcc) && model.model !== identityOf(selected))
  const adapters = adaptersOf(held.lora)
  const defaultVisible = !slot.default || showNsfw || Boolean(defaultModel && !isNsfw(defaultModel.tags))
  const selectedMeta = listed ?? detail ?? (identityOf(selected) === identityOf(slot.default ?? "") ? defaultModel : undefined)
  const selectedVisible = showNsfw || Boolean(selectedMeta && !isNsfw(selectedMeta.tags))
  const availableLoras = kind ? found.filter((model) => adapterFits(model, slot) && !adapters.some((adapter) => identityOf(String(entryOf(adapter).ref ?? "")) === model.model)) : []
  const others = alternatives.filter((model) => model.model !== identityOf(slot.default ?? ""))
  // One line for the tab on screen, by what is known, never two (cl-1258): first why it can't list (yet), else what an empty list means.
  const status: { text: string; warn?: boolean } | null = tab === "loras" && !takesLoras(slot) ? { text: "This slot takes no LoRAs." }
    : asks && isPending ? { text: "Loading choices…" }
    : asks && error ? { text: tab === "models" ? "Couldn't load models." : "Couldn't load LoRAs.", warn: true }
    : slot.family && !kind ? { text: "Model compatibility is not available yet." }
    : null
  const empty = status ? null
    : tab === "models" ? (slot.default || selected || malformed || others.length ? null : slot.family ? "No compatible models found." : "No other models fit this slot.")
    : availableLoras.length ? null : adapters.length || legacy.length ? "No more compatible LoRAs found." : "No compatible LoRAs found."
  const clearBase = () => changeSlot(store, name, slot, ({ ref: _, ...rest }) => rest)
  // Without a strength it runs at its recommended one, which Calcifer reads from its card.
  // Added, its first trigger goes after the box's prompt, in the same step (cl-968, cl-1287).
  const addLora = async (model: PickerModel) => {
    const adapter = { ref: model.model }
    const on = (held: Entry) => adaptersOf(held.lora).some((value) => identityOf(String(entryOf(value).ref ?? "")) === identityOf(model.model))
    if (on(entryOf(entryOf(store.valueOf(name, "models"))[slot.slot]))) return
    const triggers = await client.model(model.model).then((detail) => detail.triggers ?? [], () => [])
    changeSlot(store, name, slot, (held) => on(held) ? held : ({ ...held, lora: [...adaptersOf(held.lora), adapter] }), withTriggers(store, name, added(triggers)))
  }
  return <section className="model-picker-slot" data-model-slot={slot.slot}>
    <div className="model-picker-tabs" role="group" aria-label={`Choices for ${slot.slot}`}>
      <button type="button" aria-pressed={tab === "models"} onClick={() => { setTab("models"); setTyped(""); setLimit(50) }}>Models</button>
      <button type="button" aria-pressed={tab === "loras"} onClick={() => { setTab("loras"); setTyped(""); setLimit(50) }}>LoRAs</button>
    </div>
    <input type="search" className="field model-picker-search" aria-label={`Search models for ${slot.slot}`} placeholder={tab === "models" ? "Find a model" : "Find a LoRA"} value={typed} disabled={!asks} onChange={(event) => { setTyped(event.target.value); setLimit(50) }} />
    {status && <p className={`${status.warn ? "warn" : "muted"} model-picker-note`}>{status.text}</p>}
    <m.div key={tab} className="model-picker-tab-panel" initial={{ opacity: 0, y: 4 }} animate={{ opacity: 1, y: 0 }} transition={PAGE_TRANSITION}>
      {tab === "models" ? <>
        <ul className={isPlaceholderData ? "model-picker-choices is-updating" : "model-picker-choices"} role="radiogroup" aria-label={`Base model for ${slot.slot}`}>
          <li><button type="button" role="radio" aria-checked={!selected && !malformed} disabled={!defaultVisible} onClick={clearBase}>
            <span>{defaultVisible ? slot.default ? modelChoiceLabel(slot.default) : "No model selected" : defaultModel ? "Default model hidden" : "Default model"}<small>Default</small></span><span className="model-picker-choice-mark" aria-hidden="true" />
          </button></li>
          {malformed && <li><button type="button" role="radio" aria-checked="true" disabled><span>Invalid model selection</span><span className="model-picker-choice-mark" aria-hidden="true" /></button></li>}
          {selected && <li><button type="button" role="radio" aria-checked="true" disabled={!selectedValid || !selectedVisible} onClick={() => changeSlot(store, name, slot, (held) => ({ ...held, ref: selected }))}>
            <span>{selectedVisible ? modelChoiceLabel(selected) : selectedMeta ? "Selected model hidden" : "Selected model"}<small>{selectedValid ? "Selected" : selectionState.trim().replace(/^\(|\)$/g, "")}</small></span><span className="model-picker-choice-mark" aria-hidden="true" />
          </button></li>}
          {others.map((model) => <li key={model.model}><button type="button" role="radio" aria-checked="false" onClick={() => changeSlot(store, name, slot, (held) => ({ ...held, ref: model.model }))}>
            <span>{modelChoiceLabel(model.model)}</span><span className="model-picker-choice-mark" aria-hidden="true" />
          </button></li>)}
        </ul>
        {empty && <p className="muted model-picker-empty model-picker-note">{empty}</p>}
        {(selected || malformed) && <button type="button" className="tb model-picker-reset" title={slot.default ? "Use tool default" : "Remove base model"} onClick={clearBase}>{slot.default ? "Reset to default" : "Remove model"}</button>}
      </> : <>
        {adapters.length > 0 && <><h4>Added LoRAs</h4><AdapterList name={name} slot={slot} families={slot.family ? [slot.family] : []} adapters={adapters} /></>}
        {legacy.length > 0 && <div className="model-picker-legacy"><h4>Existing LoRAs</h4><AdapterList name={name} slot={null} families={slot.family ? [slot.family] : []} adapters={legacy} /></div>}
        {availableLoras.length > 0 && <><h4>Available LoRAs</h4>
        <ul className={isPlaceholderData ? "model-picker-choices is-updating" : "model-picker-choices"} aria-label={`Add LoRA for ${slot.slot}`}>
          {availableLoras.map((model) => {
            const description = descriptionOf(model)
            return (
              <li key={model.model}>
                <button type="button" className="model-picker-lora-option" onClick={() => void addLora(model)}>
                  <span>
                    <span>{modelChoiceLabel(model.model)}</span>
                    {description && (
                      <small className="model-picker-lora-description" title={description}>
                        {description}
                      </small>
                    )}
                  </span>
                </button>
              </li>
            )
          })}
        </ul></>}
        {empty && <p className="muted model-picker-empty model-picker-note">{empty}</p>}
      </>}
    </m.div>
    {Boolean(data?.older) && (limit < 100 ? <button type="button" className="tb" onClick={() => setLimit(Math.min(100, limit + 25))}>Show more choices</button> : <p className="muted">Refine the search to see more choices.</p>)}
  </section>
}

function AdapterList({ name, slot, families, adapters }: { name: string; slot: PickerSlot | null; families: string[]; adapters: unknown[] }) {
  const store = useCanvasStore()
  const change = (index: number, strength?: number) => {
    const edit = (items: unknown[]) => strength === undefined ? items.filter((_, at) => at !== index) : items.map((held, at) => at === index ? { ...entryOf(held), strength } : held)
    if (slot === null) {
      const next = edit(adaptersOf(store.valueOf(name, "lora")))
      store.putOn(name, { lora: next.length ? next : null })
    } else changeSlot(store, name, slot, (held) => ({ ...held, lora: edit(adaptersOf(held.lora)) }))
  }
  if (!adapters.length) return <p className="muted model-picker-empty">None added</p>
  return <ul className="model-picker-adapters">{adapters.map((value, index) => <Adapter key={`${index}:${String(entryOf(value).ref ?? "")}`} value={value} families={families} slot={slot ?? undefined} onRemove={() => change(index)} onStrength={(value) => change(index, value)} />)}</ul>
}

function Adapter({ value, families, slot, onRemove, onStrength }: { value: unknown; families: string[]; slot?: PickerSlot; onRemove(): void; onStrength(value: number): void }) {
  const { client } = useConnection()
  const [showNsfw] = useShowNsfw()
  const held = entryOf(value)
  const ref = typeof held.ref === "string" ? held.ref : ""
  const { data, isPending } = useQuery({
    queryKey: ["model", identityOf(ref)], queryFn: ({ signal }) => client.model(identityOf(ref), signal),
    enabled: Boolean(ref), staleTime: 60_000, retry: false,
  })
  const valid = Boolean(data?.kind === "lora" && data.family && families.includes(data.family) && identityOf(ref) !== "alibaba-pai/qwen-image-2.1-fun-acc" && (!slot || adapterFits(data, slot)))
  const strength = held.strength == null ? data?.strength ?? 1 : typeof held.strength === "number" && Number.isFinite(held.strength) ? held.strength : null
  const [draft, setDraft] = useState<string | null>(null)
  const commit = () => {
    if (draft !== null && draft.trim() && Number.isFinite(Number(draft))) onStrength(Number(draft))
    setDraft(null)
  }
  const word = ref ? modelChoiceLabel(ref) : "Unknown adapter"
  if (!showNsfw && (!data || isNsfw(data.tags))) return null
  return <li className={`model-picker-adapter ${valid ? "" : "invalid"}`}>
    <span className="model-picker-adapter-name">{word}{!valid && <small>{ref && isPending ? "Checking compatibility…" : !data ? "Compatibility unavailable" : "Incompatible with this model slot"}</small>}{strength === null && <small>Enter a valid strength.</small>}</span>
    <label className="model-picker-strength"><span>Strength</span><input className="field" type="number" step="0.05" aria-label={`Strength of ${word}`} disabled={!valid} value={draft ?? (strength === null ? "" : String(strength))} onChange={(event) => setDraft(event.target.value)} onBlur={commit} onKeyDown={(event) => { if (event.key === "Enter") { event.preventDefault(); commit() } }} /></label>
    <button type="button" className="iconb" aria-label={`Remove ${word}`} title={`Remove ${word}`} onClick={onRemove}><Icon name="trash" /></button>
  </li>
}

function RewriterSlot({
  name,
  nativeRewriter,
  choice,
}: {
  name: string
  nativeRewriter: ToolRewriter
  choice: EnhancementChoice
}) {
  const store = useCanvasStore()
  const projectId = store.projectId
  const nodeId = store.idOf(name) ?? name
  const draftId = store.activeDraftIdOf(name)
  const useAuto = () => {
    rewriteStore.cancelDraft(projectId, nodeId, draftId)
    store.putOn(name, { rewriter: null })
  }
  const useQwen4 = () => {
    rewriteStore.cancelDraft(projectId, nodeId, draftId)
    store.putOn(name, { rewriter: "qwen4" })
  }
  const useOff = () => {
    rewriteStore.optOutDraft(projectId, nodeId, draftId)
    store.putOn(name, { rewriter: "off" })
  }
  const isAuto = choice.mode === "auto" || choice.mode === "native"
  const isQwen4 = choice.mode === "qwen4"
  const isOff = choice.mode === "off"
  return (
    <section className="model-picker-slot" data-model-slot="__rewriter">
      <ul className="model-picker-choices" role="radiogroup" aria-label="Prompt helper">
        <li>
          <button type="button" role="radio" aria-checked={isAuto} onClick={useAuto}>
            <span>
              Auto ({nativeRewriter.label})
              <small>Default · Native{nativeRewriter.description ? ` · ${nativeRewriter.description}` : ""}</small>
            </span>
            <span className="model-picker-choice-mark" aria-hidden="true" />
          </button>
        </li>
        <li>
          <button type="button" role="radio" aria-checked={isQwen4} onClick={useQwen4}>
            <span>
              {DEFAULT_REWRITER_LABEL}
              <small>Cozy universal prompt enhancer</small>
            </span>
            <span className="model-picker-choice-mark" aria-hidden="true" />
          </button>
        </li>
        <li>
          <button type="button" role="radio" aria-checked={isOff} onClick={useOff}>
            <span>
              Off (Raw)
              <small>Send your Original prompt verbatim with zero enhancement</small>
            </span>
            <span className="model-picker-choice-mark" aria-hidden="true" />
          </button>
        </li>
      </ul>
      <p className="muted model-picker-note">Automatically prepares an enhanced draft as you write — your Original prompt stays editable.</p>
      {!isAuto && (
        <button type="button" className="tb model-picker-reset" title="Use Auto default prompt enhancer" onClick={useAuto}>
          Reset to Auto
        </button>
      )}
    </section>
  )
}

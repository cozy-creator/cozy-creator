import { useQuery } from "@tanstack/react-query"
import { createContext, type Dispatch, type DragEvent, type FocusEvent, type PointerEvent, type ReactNode, type SetStateAction, useContext, useEffect, useId, useLayoutEffect, useRef, useState } from "react"
import { createPortal } from "react-dom"
import type { ToolField } from "../api/calcifer"
import { runFullQuery } from "../api/queries"
import { useConnection } from "../app/Connection"
import type { Media } from "../types"
import { Icon } from "../ui/Icon"
import { say } from "../ui/notes"
import { useSignal } from "../ui/signal"
import { isAutoTool } from "./autoRoute"
import { progressOfBeats } from "./beatProgress"
import type { CanvasStore, ElementView } from "./CanvasStore"
import { carriedAt, carriedFile, LET_GO } from "./carry"
import { ClipRange } from "./ClipRange"
import { useCanvasStore, useElement } from "./context"
import { atDefault, fieldsOf, fieldWords, fullRows, mainText, newRow, optionWord, timedList, totalOf, WANTED } from "./controls"
import { type AnchoredMenuPlacement, computeAnchoredMenuPlacement, faceRefKey, projectMediaCandidates } from "./faceIdentity"
import { sortChoiceOptions } from "./fieldOptions"
import { Answer, Spread, Thumb, useWords } from "./Media"
import { partitionAssetEditFields } from "./megapixelsBar"
import { MentionText } from "./MentionText"
import { PromptRewriteField } from "./PromptRewriteBar"
import { promptPlaceholder, promptStarter } from "./promptTemplates"
import { effectivePromptText, toolSupportsNegativePrompt } from "./enhancedPrompts"
import { enhancedModelKey, isRewritablePromptField } from "./rewrite"
import { angleOf, baseOf, degrees, FPS, framesIn, rangeOf, ranged, timecode } from "./ranges"
import { useClosesInPlace } from "./RenderOnNew"
import { RenderTime } from "./RenderTime"
import { makes, makingRun, valuesOf, watched } from "./shown"
import { mentionsIn, type Row, rowsIn, textsIn } from "./text"
import { UNSUPPORTED, UnsupportedNote } from "./Unsupported"
import { WhenOff, whenOff } from "./When"
import "./FocusParameters.css"

/** Where a field's value is, and how it's changed: what's typed waits for a pause, what's set is written at once, and unset takes its key away. */
export interface Bound {
  value: unknown
  draft(next: unknown): void
  write(next: unknown): void
  unset(): void
  save(): void
}

/** A field of the box itself. */
export function topBound(store: CanvasStore, name: string, field: string): Bound {
  return {
    value: store.valueOf(name, field),
    draft: (next) => store.setDraft(name, field, next),
    write: (next) => void store.setField(name, field, next),
    unset: () => void store.setField(name, field, null),
    save: () => void store.save(name),
  }
}

const isRow = (value: unknown): value is Row => typeof value === "object" && value !== null && !Array.isArray(value)

/** A member of a row or a block: written as the whole of what holds it. */
function memberBound(parent: Bound, field: string): Bound {
  const row = isRow(parent.value) ? parent.value : {}
  const without = () => Object.fromEntries(Object.entries(row).filter(([key]) => key !== field))
  return {
    value: row[field],
    draft: (next) => parent.draft({ ...row, [field]: next }),
    write: (next) => parent.write({ ...row, [field]: next }),
    unset: () => parent.write(without()),
    save: parent.save,
  }
}

const said = (value: unknown): string => (typeof value === "string" ? value : "")

interface Drawn {
  name: string
  field: ToolField
  bound: Bound
  view: ElementView
  /** Where it is in the box, as `data-field` says: `beats.0.description`. */
  place: string
  /** What a reader hears it called. */
  label: string
  focus?: boolean
  /** Its name is beside it: under More, or in a block. */
  named?: boolean
  /** A field of the box's own face, under its label. */
  block?: boolean
  /** In the frame, over the pictures it mentions: none of them small under it. */
  framed?: boolean
}

/** Its reset, when it isn't at its default: unset takes its key out of the file. */
function Reset({ field, bound }: { field: ToolField; bound: Bound }) {
  if (atDefault(field, bound.value)) return null
  return (
    <button type="button" className="reset canvas-control" aria-label={`Reset ${field.label}`} title="Reset to default" onClick={bound.unset}>
      ↺
    </button>
  )
}

/** Words, or a prompt: chips for what it mentions, and what its tool can't use there struck through, never sent (cl-944). */
function TextField({ name, field, bound, view, place, label, focus, named, block, framed }: Drawn) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  // In the frame its pictures are the frame's (Backdrop); elsewhere, small beside it.
  const sections = Boolean(useContext(Sections))
  const inFrame = sections || Boolean(framed)
  const value = said(bound.value)
  const placeholder = promptPlaceholder(view.asset?.tool, place, field.placeholder) ?? (named ? "" : undefined)
  const starter = promptStarter(view.asset?.tool, place)
  const canInsertExample = Boolean(starter && !value.trim())
  const insertExample = starter ? () => bound.write(starter) : undefined
  const missing = view.asset?.missing ?? []
  const allFields = view.asset ? fieldsOf(view.asset, tools) : []
  const mainField = place === field.field && view.asset ? mainText(allFields)?.field : undefined
  const isPrimaryPrompt = Boolean(mainField && place === mainField)
  const supportsNegative = toolSupportsNegativePrompt(allFields)
  const rewritable = !isAutoTool(view.asset?.tool) && isRewritablePromptField(field, mainField)
  const submit = field.type === "prompt" || isPrimaryPrompt ? () => store.run(name) : undefined
  const text = rewritable ? (
    <PromptRewriteField
      name={name}
      place={place}
      label={label}
      view={view}
      value={value}
      framed={Boolean(framed) && !sections}
      isPrimary={isPrimaryPrompt}
      supportsNegative={supportsNegative}
      onDraft={bound.draft}
      onSave={bound.save}
      onSubmit={submit}
      onInsertExample={canInsertExample ? insertExample : undefined}
    >
      {({ editorKey, value: activeValue, label: activeLabel, placeholder: activePlaceholder, onUserDraft, onUserSave, onUserSubmit }) => (
        <MentionText
          key={editorKey}
          asset={name}
          place={place}
          field={field}
          value={activeValue}
          label={activeLabel}
          placeholder={activePlaceholder ?? placeholder}
          missing={missing}
          focus={focus}
          thumbs={!inFrame}
          onDraft={onUserDraft}
          onSave={onUserSave}
          onSubmit={onUserSubmit}
        />
      )}
    </PromptRewriteField>
  ) : starter && insertExample ? (
    <div className={`prompt-field ${Boolean(framed) && !sections ? "framed" : ""}`}>
      <MentionText
        asset={name}
        place={place}
        field={field}
        value={value}
        label={label}
        placeholder={placeholder}
        missing={missing}
        focus={focus}
        thumbs={!inFrame}
        onDraft={bound.draft}
        onSave={bound.save}
        onSubmit={submit}
      />
      {canInsertExample && (
        <div className="prompt-rewrite-bar canvas-control">
          <button
            type="button"
            className="prompt-rewrite-btn prompt-example-btn canvas-control"
            aria-label={`Insert example for ${label}`}
            title="Insert an example prompt"
            onMouseDown={(event) => event.preventDefault()}
            onClick={insertExample}
          >
            Insert example
          </button>
        </div>
      )}
    </div>
  ) : (
    <MentionText
      asset={name}
      place={place}
      field={field}
      value={value}
      label={label}
      placeholder={placeholder}
      missing={missing}
      focus={focus}
      thumbs={!inFrame}
      onDraft={bound.draft}
      onSave={bound.save}
      onSubmit={submit}
    />
  )
  if (named)
    return (
      <div className="slide text-row">
        <span className="ctl-name">{field.label}</span>
        <div className="text-box">{text}</div>
      </div>
    )
  if (!block) return text
  return (
    <div className="field-block">
      <span className="block-label">{field.label}</span>
      {text}
    </div>
  )
}

/** A switch, or with Auto three: Auto, On and Off. */
function ToggleField({ field, bound, label }: Drawn) {
  const value = bound.value ?? field.default
  if (field.auto) {
    const options: [string, boolean | null][] = [["Auto", null], ["On", true], ["Off", false]]
    return (
      <div className="slide" role="radiogroup" aria-label={label}>
        <span className="ctl-name">{field.label}</span>
        <span className="segments">
          {options.map(([word, is]) => (
            <button key={word} type="button" role="radio" aria-checked={(value ?? null) === is} className={`seg canvas-control ${(value ?? null) === is ? "on" : ""}`} onClick={() => (is === null ? bound.unset() : bound.write(is))}>
              {word}
            </button>
          ))}
        </span>
      </div>
    )
  }
  return (
    <label className="slide toggle-row">
      <span className="ctl-name">{field.label}</span>
      <input className="toggle-switch canvas-control" type="checkbox" role="switch" aria-label={label} checked={value === true} onChange={(event) => bound.write(event.target.checked)} />
      <Reset field={field} bound={bound} />
    </label>
  )
}

/** A slider and its value, written as it's let go. With Auto, unset is Auto. */
function NumberField({ field, bound, label }: Drawn) {
  const held = typeof bound.value === "number" ? bound.value : undefined
  const fallback = typeof field.default === "number" ? field.default : (field.min ?? 0)
  const [moving, setMoving] = useState<number | null>(null)
  const shown = moving ?? held ?? fallback
  const auto = field.auto && held === undefined && moving === null
  const done = () => {
    if (moving !== null && moving !== held) bound.write(moving)
    setMoving(null)
  }
  return (
    <label className={`slide ${auto ? "auto" : ""}`} title={field.label}>
      <span className="ctl-name">{field.label}</span>
      <input
        className="canvas-control"
        type="range"
        aria-label={label}
        min={field.min ?? undefined}
        max={Math.max(field.max ?? 0, shown)}
        step={field.step ?? (field.integer ? 1 : "any")}
        value={shown}
        onChange={(event) => setMoving(Number(event.target.value))}
        onPointerUp={done}
        onKeyUp={done}
      />
      <span className="num">{auto ? "Auto" : `${shown}${field.unit ? ` ${field.unit}` : ""}`}</span>
      {field.auto && held !== undefined ? (
        <button type="button" className="reset canvas-control" aria-label={`${field.label}: Auto`} title="Auto" onClick={bound.unset}>
          Auto
        </button>
      ) : (
        <Reset field={field} bound={bound} />
      )}
    </label>
  )
}

/** Options that each say what they are: a menu of their words and, under it, what the chosen one does. The browser's own menu, which
 *  nothing clips: the list this drew itself opened inside the box it sits at the bottom of and was cut off by it (Paul, 11-16, on H3
 *  Edit's Edit: "clipped by the bounding box it's inside of, so it's impossible (almost) to do anything with it"). */
/** A choice's options, and a value it holds that isn't one of them (a preset's other value, or one written past them) as itself beside them. */
const withHeld = (listed: unknown[], held: unknown) => {
  const sorted = sortChoiceOptions(listed)
  return held == null || sorted.some((option) => JSON.stringify(option) === JSON.stringify(held))
    ? sorted
    : sortChoiceOptions([...sorted, held])
}

function Described({ field, bound, label }: Drawn) {
  const listed = field.options ?? []
  const automatic = listed.find((option) => typeof option === "string" && option.toLowerCase() === "auto")
  const held = bound.value ?? field.default ?? (field.auto ? automatic : undefined)
  const options = withHeld(listed, held)
  const at = options.findIndex((option) => JSON.stringify(option) === JSON.stringify(held))
  const says = at < 0 ? undefined : field.descriptions?.[String(options[at])]
  const unset = field.auto && automatic === undefined
  return (
    <div className="slide described">
      <span className="ctl-name">{field.label}</span>
      <select className="field canvas-control" aria-label={label} value={at} onChange={(event) => Number(event.target.value) < 0 ? bound.unset() : bound.write(options[Number(event.target.value)])}>
        <option value={-1} disabled={!unset} hidden={!unset}>{field.placeholder ?? (unset ? "Auto" : "Choose…")}</option>
        {options.map((option, i) => (
          <option key={i} value={i} title={field.descriptions?.[String(option)]}>
            {optionWord(field, option)}
          </option>
        ))}
      </select>
      <Reset field={field} bound={bound} />
      {says && <span className="described-says muted">{says}</span>}
    </div>
  )
}

/** Up to four choices side by side, more in a menu, unset among them where it's a choice: it says its placeholder, else Auto. Options that say
 *  what they are, a menu with the chosen one's line under it. */
function ChoiceField(props: Drawn) {
  const { field, bound, label } = props
  if (field.descriptions && Object.keys(field.descriptions).length) return <Described {...props} />
  const listed = field.options ?? []
  const automatic = listed.find((option) => typeof option === "string" && option.toLowerCase() === "auto")
  const held = bound.value ?? field.default ?? (field.auto ? automatic : undefined)
  const options = withHeld(listed, held)
  const at = options.findIndex((option) => JSON.stringify(option) === JSON.stringify(held))
  const unset = field.placeholder ?? "Auto"
  const unsetChoice = field.auto && automatic === undefined
  if (options.length + Number(unsetChoice) <= 4) {
    return (
      <div className="slide" role="radiogroup" aria-label={label}>
        <span className="ctl-name">{field.label}</span>
        <span className="segments">
          {unsetChoice && <button type="button" role="radio" aria-checked={at < 0} className={`seg canvas-control ${at < 0 ? "on" : ""}`} onClick={bound.unset}>{unset}</button>}
          {options.map((option, i) => (
            <button key={i} type="button" role="radio" aria-checked={i === at} className={`seg canvas-control ${i === at ? "on" : ""}`} onClick={() => bound.write(option)}>
              {optionWord(field, option)}
            </button>
          ))}
        </span>
        <Reset field={field} bound={bound} />
      </div>
    )
  }
  return (
    <label className="slide">
      <span className="ctl-name">{field.label}</span>
      <select className="field canvas-control" aria-label={label} value={at} onChange={(event) => Number(event.target.value) < 0 ? bound.unset() : bound.write(options[Number(event.target.value)])}>
        <option value={-1} disabled={!unsetChoice} hidden={!unsetChoice}>
          {unsetChoice ? unset : ""}
        </option>
        {options.map((option, i) => (
          <option key={i} value={i}>
            {optionWord(field, option)}
          </option>
        ))}
      </select>
      <Reset field={field} bound={bound} />
    </label>
  )
}

/** Random, or a number kept. */
function SeedField({ field, bound, label }: Drawn) {
  const held = typeof bound.value === "number" ? bound.value : null
  return (
    <div className="slide" role="group" aria-label={label}>
      <span className="ctl-name">{field.label}</span>
      <span className="segments">
        <button type="button" className={`seg canvas-control ${held === null ? "on" : ""}`} aria-pressed={held === null} onClick={bound.unset}>
          Random
        </button>
        <button type="button" className={`seg canvas-control ${held !== null ? "on" : ""}`} aria-pressed={held !== null} onClick={() => held === null && bound.write(Math.floor(Math.random() * 2 ** 31))}>
          Fixed
        </button>
      </span>
      {held !== null && (
        <input
          className="field seed canvas-control"
          type="number"
          aria-label={`${label} number`}
          min={0}
          step={1}
          defaultValue={held}
          key={held}
          onBlur={(event) => {
            const typed = Number(event.target.value)
            if (Number.isInteger(typed) && typed >= 0 && typed !== held) bound.write(typed)
          }}
          onKeyDown={(event) => event.key === "Enter" && event.currentTarget.blur()}
        />
      )}
    </div>
  )
}

/** What a mention would put in a slot that takes `accept`, or why it can't: by what the box it names is. */
export function whyNotIn(store: CanvasStore, accept: Media | undefined, mention: string, besides: string, label: string): string | null {
  const said = store.mentionOf(mention, besides)
  if (!said) return `${baseOf(mention)} isn't in this project`
  const kind = store.kindOf(mention, besides)
  if (!accept || kind === accept) return null
  return `${label} takes ${WANTED[accept]}, and ${baseOf(mention)} is ${kind === "text" ? "text" : (WANTED[kind as Media] ?? "a file")}`
}

/** A slot's file: its thumbnail, and on a video its in and out. One its tool can't use, written by hand, is struck through, saying why: a render
 *  leaves it out (decision 8, cl-944). */
function Held({ name, mention, label, wrong, onRange, onOff }: { name: string; mention: string; label: string; wrong: string | null; onRange(next: string): void; onOff(): void }) {
  const store = useCanvasStore()
  const said = store.mentionOf(mention, name)
  useElement(said?.name ?? "")
  const file = store.fileOf(mention, name)
  const range = rangeOf(mention)
  const angled = angleOf(mention)
  const missing = !said || said.gone
  const fps = file?.fps ?? FPS
  const frames = framesIn(file?.duration_ms, fps)
  return (
    <div className={`slot-held ${missing ? "missing" : ""}`}>
      <span className={`chip ${wrong && !missing ? UNSUPPORTED : ""}`} title={wrong && !missing ? wrong : mention} data-mention={mention}>
        {baseOf(mention)}
        {range && ` ${timecode(range.from, fps)}–${timecode(range.to ?? frames, fps)}`}
        {angled && ` ${degrees(angled)}`}
        <button type="button" className="canvas-control" aria-label={`Remove ${baseOf(mention)} from ${label}`} onClick={onOff}>
          ×
        </button>
      </span>
      {file && !file.absent && file.field === "image" && (
        <span className="slot-thumb">
          <Thumb sha256={file.sha256} cardWidth={120} />
        </span>
      )}
      {file && !file.absent && file.field === "video" && !angled && (
        <ClipRange
          sha256={file.sha256}
          frames={frames}
          fps={fps}
          from={range?.from ?? 0}
          to={range?.to ?? frames}
          width={240}
          label={`${label}: ${baseOf(mention)}`}
          onSet={(from, to) => onRange(ranged(baseOf(mention), from, to, frames))}
        />
      )}
    </div>
  )
}

/** A drop target: a box or one of its versions, or `<name>` typed in it. What it can't take is refused at the drop, with why, and said as it's carried over. */
function SlotField({ name, field, bound, view, label, place, siblings }: Drawn & { siblings?: Row }) {
  const store = useCanvasStore()
  useSignal(store.names)
  const slot = useRef<HTMLDivElement>(null)
  const pickerWrap = useRef<HTMLSpanElement>(null)
  const pickerBtn = useRef<HTMLButtonElement>(null)
  const pickerMenu = useRef<HTMLDivElement>(null)
  const [typed, setTyped] = useState("")
  const [pickerOpen, setPickerOpen] = useState(false)
  const [menuPos, setMenuPos] = useState<AnchoredMenuPlacement | null>(null)
  const value = bound.value
  const held = (Array.isArray(value) ? value : [value]).flatMap((item) => (typeof item === "string" ? mentionsIn(item) : []))
  const write = (mentions: string[]) => {
    const said = mentions.map((one) => `<${one}>`)
    if (!said.length) return bound.unset()
    bound.write(field.multiple ? said : said[0])
  }
  const refusal = (mention: string) => whyNotIn(store, (field.accept as Media | null) ?? undefined, mention, name, field.label)
  const take = (mentions: string[]) => {
    const fresh = mentions.filter((one) => store.resolveName(baseOf(one)) !== store.resolveName(name))
    const why = fresh.map(refusal).find(Boolean)
    if (why) return void say(why)
    if (fresh.length) write(field.multiple ? [...held, ...fresh] : fresh.slice(-1))
  }
  useClosesInPlace(
    pickerOpen,
    (element) => Boolean(pickerWrap.current?.contains(element) || pickerMenu.current?.contains(element)),
    () => setPickerOpen(false),
  )
  useEffect(() => {
    setPickerOpen(false)
  }, [name, place])
  useLayoutEffect(() => {
    if (!pickerOpen) {
      setMenuPos(null)
      return
    }
    const update = () => {
      const rect = pickerBtn.current?.getBoundingClientRect()
      if (!rect) return
      setMenuPos(computeAnchoredMenuPlacement(rect, { width: window.innerWidth, height: window.innerHeight }))
    }
    update()
    window.addEventListener("resize", update)
    window.addEventListener("scroll", update, true)
    return () => {
      window.removeEventListener("resize", update)
      window.removeEventListener("scroll", update, true)
    }
  }, [pickerOpen, held.length])
  useEffect(() => {
    const el = slot.current
    if (!el) return
    store.dropTargets.set(el, { over: () => {}, whyNot: (names) => names.map(refusal).find(Boolean) ?? null, drop: take })
    return () => void store.dropTargets.delete(el)
  })
  const spans = field.spans ? spanOf(store, name, field, held[0], siblings) : null
  const refusing = useSignal(store.refusing)
  const [carried, setCarried] = useState(false)
  // A take carried over it says whether it takes it, and let go on it, it's that take.
  useEffect(
    () =>
      carriedAt.subscribe(() => {
        const at = carriedAt.get()
        const rect = carriedFile.get() && at ? slot.current?.getBoundingClientRect() : undefined
        setCarried(Boolean(at && rect && at.x >= rect.left && at.x <= rect.right && at.y >= rect.top && at.y <= rect.bottom))
      }),
    [],
  )
  useEffect(() => {
    const el = slot.current
    if (!el) return
    const heard = (event: Event) => {
      const mention = store.carriedVersion(name)
      if (!mention) return
      event.stopPropagation()
      setCarried(false)
      take([mention])
    }
    el.addEventListener(LET_GO, heard)
    return () => el.removeEventListener(LET_GO, heard)
  })
  const version = carried ? store.carriedVersion(name) : null
  const why = (refusing && refusing.el === slot.current ? refusing.why : null) ?? (version ? refusal(version) : null)
  const candidates = projectMediaCandidates({
    names: store.namesLike("", name),
    kindOf: (mention) => {
      const ref = store.mentionOf(mention, name)
      if (!ref || ref.gone) return undefined
      return store.kindOf(mention, name)
    },
    fileOf: (mention) => store.fileOf(mention, name),
    accept: field.accept,
    selfAsset: view.asset,
    includeSelfVersion: !field.multiple,
  })
  const heldKeys = new Set(held.map((one) => faceRefKey(one)))
  const togglePicked = (mention: string) => {
    const key = faceRefKey(mention)
    if (field.multiple && heldKeys.has(key)) {
      write(held.filter((other) => faceRefKey(other) !== key))
      return
    }
    take([mention])
    if (!field.multiple) setPickerOpen(false)
  }
  const acceptKind: Media = field.accept === "video" || field.accept === "audio" ? field.accept : "image"
  const wantedLabel = field.accept === "file" ? "a file" : WANTED[acceptKind]
  const pickerIcon = acceptKind === "video" ? "video" : acceptKind === "audio" ? "sound" : "picture"
  return (
    <div
      className={`slot-control ${held.length ? "filled" : ""} ${why ? "refuses" : ""}`}
      ref={slot}
      data-drop-target=""
      data-field={place}
      data-accept={field.accept}
      role="group"
      aria-label={label}
    >
      <span className="ctl-name">{field.label}</span>
      {why && <span className="refusal">{why}</span>}
      {held.map((one, i) => (
        <Held key={`${i}:${baseOf(one)}`} name={name} mention={one} label={field.label} wrong={view.asset?.unused?.find((unused) => unused.at === place && unused.mention === one)?.why ?? null} onOff={() => write(held.filter((other) => other !== one))} onRange={(next) => write(held.map((other) => (other === one ? next : other)))} />
      ))}
      {(!held.length || field.multiple) && (
        <>
          <input
            className="slot-type canvas-control"
            aria-label={`${label}: a name`}
            placeholder={`Drag ${wantedLabel} here`}
            value={typed}
            onChange={(event) => setTyped(event.target.value)}
            onKeyDown={(event) => {
              if (event.key !== "Enter") return
              const mention = typed.trim().replace(/^<|>$/g, "")
              if (!mention) return
              setTyped("")
              take([mention])
            }}
          />
          {candidates.length > 0 && (
            <span ref={pickerWrap} className="slot-picker-wrap">
              <button
                ref={pickerBtn}
                type="button"
                className="slot-picker-btn canvas-control"
                data-slot-picker={place}
                aria-haspopup="listbox"
                aria-expanded={pickerOpen}
                aria-label={`Pick ${field.label.toLowerCase()} from project`}
                title={`Pick ${wantedLabel} from this project`}
                onClick={() => setPickerOpen((was) => !was)}
              >
                <Icon name={pickerIcon} />
                <span>{field.multiple && held.length ? "+ Pick" : "Pick"}</span>
              </button>
              {pickerOpen &&
                menuPos &&
                createPortal(
                  <div
                    ref={pickerMenu}
                    className="slot-picker-menu canvas-control"
                    style={{
                      left: menuPos.left,
                      ...(menuPos.bottom !== undefined ? { bottom: menuPos.bottom } : { top: menuPos.top }),
                      maxHeight: menuPos.maxHeight,
                    }}
                    role="listbox"
                    aria-label={`Choose ${field.label.toLowerCase()}`}
                    aria-multiselectable={field.multiple || undefined}
                    onPointerDown={(event) => event.stopPropagation()}
                    onClick={(event) => event.stopPropagation()}
                  >
                    {candidates.map((candidate) => {
                      const selected = heldKeys.has(faceRefKey(candidate.mention))
                      return (
                        <button
                          key={candidate.mention}
                          type="button"
                          role="option"
                          aria-selected={selected}
                          data-slot-option={candidate.mention}
                          className={`face-id-picker-option canvas-control ${selected ? "selected" : ""}`}
                          onClick={() => togglePicked(candidate.mention)}
                        >
                          <span className="face-id-picker-thumb" aria-hidden="true">
                            {candidate.sha256 ? <Thumb sha256={candidate.sha256} cardWidth={64} /> : <Icon name={pickerIcon} />}
                          </span>
                          <span className="face-id-picker-name">{candidate.label}</span>
                          {selected && (
                            <span className="face-id-picker-check" aria-hidden="true">
                              <Icon name="check" />
                            </span>
                          )}
                        </button>
                      )
                    })}
                  </div>,
                  document.body,
                )}
            </span>
          )}
        </>
      )}
      {spans && <span className={`spans ${spans.differs ? "warn" : ""}`}>{spans.says}</span>}
      {view.asset?.missing?.some((gone) => held.includes(gone)) && <span className="muted">No longer in this project</span>}
      <UnsupportedNote unused={(view.asset?.unused ?? []).filter((one) => one.at === place && held.includes(one.mention))} />
    </div>
  )
}

/** A slot whose video is the timeline of a list group's rows: both lengths, and a warning when they differ. */
function spanOf(store: CanvasStore, name: string, field: ToolField, mention: string | undefined, siblings: Row | undefined) {
  if (!mention || !field.spans) return null
  const tool = store.tools.get().get(store.get(name)?.asset?.tool ?? "")
  const group = (tool?.fields ?? []).find((held) => held.field === field.spans)
  const rows = rowsIn(siblings ? siblings[field.spans] : store.valueOf(name, field.spans))
  const total = group && totalOf(group, fullRows(group, rows))
  const file = store.fileOf(mention, name)
  if (!total || !file?.duration_ms || angleOf(mention)) return null
  const fps = file.fps ?? FPS
  const range = rangeOf(mention)
  const frames = (range?.to ?? framesIn(file.duration_ms, fps)) - (range?.from ?? 0)
  const seconds = Math.round((frames / fps) * 10) / 10
  const differs = Math.abs(seconds - total.sum) >= 0.5
  const unit = total.member.unit ?? "s"
  return { differs, says: differs ? `${field.label} is ${seconds} ${unit}, but the ${group.label.toLowerCase()} add up to ${total.sum} ${unit}, so the ${field.label.toLowerCase()}'s length is used` : `${seconds} ${unit}` }
}

/** One row of a list, or a block: each member drawn by these same rules. */
function Members({ name, group, bound, view, place, label, focus = false }: { name: string; group: ToolField; bound: Bound; view: ElementView; place: string; label: string; focus?: boolean }) {
  const members = (group.members ?? []).filter((member) => !member.hidden)
  const row = isRow(bound.value) ? bound.value : {}
  const firstText = members.find((member) => member.type === "prompt" || member.type === "words")?.field
  const each = (member: ToolField) => (
    <WhenOff key={member.field} why={whenOff(member, members, (peer) => row[peer])}>
      <FieldControl
        name={name}
        field={member}
        bound={memberBound(bound, member.field)}
        view={view}
        place={`${place}.${member.field}`}
        label={member.type === "prompt" || member.type === "words" ? label : `${label}'s ${member.label.toLowerCase()}`}
        focus={focus && member.field === firstText}
        named={member.type === "group" || !(member.type === "prompt" || member.type === "words")}
        siblings={row}
      />
    </WhenOff>
  )
  return (
    <>
      {members.filter((member) => member.type === "prompt" || member.type === "words").map(each)}
      <div className="beat-time">{members.filter((member) => member.type !== "prompt" && member.type !== "words" && member.type !== "group").map(each)}</div>
      {members.filter((member) => member.type === "group").map(each)}
    </>
  )
}

/** Rows, each its members, with + and × down to its least and up to its most, dragged by the grip to reorder. A file holding fewer shows them, to write in, and holds them once one's touched. */
function ListGroup({ name, field, bound, view, place, focus }: Drawn) {
  const store = useCanvasStore()
  const { client } = useConnection()
  const focused = useSignal(store.focusedName)
  const rows = fullRows(field, rowsIn(bound.value))
  const sections = useContext(Sections)
  const accordion = Boolean(sections) || (view.asset?.kind === "video" && view.hereWords && timedList(field))
  const run = accordion && focused === name ? watched(view)?.run : undefined
  const live = view.run?.number === run ? view.run : undefined
  const settled = (status: string | undefined) => status === "completed" || status === "failed" || status === "canceled"
  const enabled = Boolean(store.projectId) && run !== undefined && !settled(live?.status)
  const { data: full } = useQuery({
    ...runFullQuery(client, store.projectId ?? "", run ?? 0, live?.settled_at_ms ?? 0),
    enabled,
    refetchInterval: (query) => enabled && !settled(query.state.data?.status) ? 1000 : false,
    refetchIntervalInBackground: false,
  })
  const progress = run === undefined ? null : progressOfBeats(field, rows, full)
  const timing = field.members?.find((member) => member.total)
  const cut = accordion && view.continuing ? view.continuing.beats_from ?? view.continuing.out_frame / (view.continuingFps ?? 24) : 0
  let elapsed = 0
  const kept = rows.map((value) => {
    const duration = timing ? Number(value[timing.field] ?? timing.default) : NaN
    elapsed += Number.isFinite(duration) && duration > 0 ? duration : NaN
    return cut > 0 && elapsed <= cut + 1e-6
  })
  const keptCount = kept.filter(Boolean).length
  const [own, setOwn] = useState<number | null>(() => keptCount < rows.length ? keptCount : null)
  // In the frame, one section is open at a time, its first prompt's or a row's.
  const [expanded, setExpanded] = sections ? [sections.row, sections.setRow] as const : [own, setOwn] as const
  const panelId = useId()
  // A new continuation opens its first unfinished Beat; editing rows keeps the chosen accordion open.
  // biome-ignore lint/correctness/useExhaustiveDependencies: only a changed continuation resets which Beat is open
  useEffect(() => { if (!sections || view.continuing) setExpanded(keptCount < rows.length ? keptCount : null) }, [view.continuing])
  const called = field.label.replace(/s$/, "")
  const least = field.min_items ?? 0
  const list = useRef<HTMLDivElement>(null)
  const [moving, setMoving] = useState<{ from: number; to: number } | null>(null)
  const movingNow = useRef<{ from: number; to: number } | null>(null)
  const move = (next: { from: number; to: number } | null) => { movingNow.current = next; setMoving(next) }
  const drop = () => {
    const held = movingNow.current
    if (held && held.to !== held.from) {
      const next = [...rows]
      const [one] = next.splice(held.from, 1)
      next.splice(held.to, 0, one)
      bound.write(next)
      if (accordion) setExpanded((open) => open === null ? null : open === held.from ? held.to : held.from < open && held.to >= open ? open - 1 : held.from > open && held.to <= open ? open + 1 : open)
    }
    move(null)
  }
  const rowBound = (i: number): Bound => ({
    value: rows[i],
    draft: (next) => { if (!kept[i]) bound.draft(rows.map((other, at) => (at === i ? next : other))) },
    write: (next) => { if (!kept[i]) bound.write(rows.map((other, at) => (at === i ? next : other))) },
    unset: () => { if (!kept[i]) bound.write(rows.filter((_, at) => at !== i)) },
    save: () => { if (!kept[i]) bound.save() },
  })
  const slotAt = (y: number) => {
    const held = [...(list.current?.querySelectorAll<HTMLElement>(":scope > .beat") ?? [])]
    const at = held.findIndex((el) => y < el.getBoundingClientRect().top + el.getBoundingClientRect().height / 2)
    return Math.max(keptCount, at < 0 ? held.length - 1 : at)
  }
  const grip = (i: number) => ({
    onPointerDown(event: PointerEvent<HTMLElement>) {
      event.stopPropagation()
      if (event.button !== 0 || event.pointerType === "mouse") return
      event.currentTarget.setPointerCapture(event.pointerId)
      move({ from: i, to: i })
    },
    onPointerMove(event: PointerEvent<HTMLElement>) {
      if (movingNow.current) move({ ...movingNow.current, to: slotAt(event.clientY) })
    },
    onPointerUp() { if (movingNow.current) drop() },
    onPointerCancel(event: PointerEvent<HTMLElement>) { if (event.pointerType !== "mouse") move(null) },
    draggable: true,
    onDragStart(event: DragEvent<HTMLElement>) {
      event.stopPropagation()
      event.dataTransfer.effectAllowed = "move"
      event.dataTransfer.setData("application/x-cozy-beat", String(i))
      const card = event.currentTarget.closest<HTMLElement>(".beat")
      if (card) {
        const rect = card.getBoundingClientRect()
        event.dataTransfer.setDragImage(card, event.clientX - rect.left, event.clientY - rect.top)
      }
      move({ from: i, to: i })
    },
    onDragEnd() { move(null) },
  })
  const add = rows.length < (field.max_items ?? Infinity) && (
    <button type="button" className="add-beat canvas-control" title={`Add a ${called.toLowerCase()}`} onClick={() => { bound.write([...rows, newRow(field)]); if (accordion) setExpanded(rows.length) }}>
      + {called}
    </button>
  )
  const total = totalOf(field, rows)
  const previewMember = field.members?.find((member) => member.type === "prompt" || member.type === "words")
  return (
    <div className="beats-edit" role="group" aria-label={field.label} data-field={place} ref={list}
      onDragOver={(event) => {
        if (!movingNow.current) return
        event.preventDefault()
        event.stopPropagation()
        event.dataTransfer.dropEffect = "move"
        move({ ...movingNow.current, to: slotAt(event.clientY) })
      }}
      onDrop={(event) => {
        if (!movingNow.current) return
        event.preventDefault()
        event.stopPropagation()
        drop()
      }}>
      {rows.map((value, i) => {
        const status = progress?.[i]
        const statusWord = status?.state === "skipped" ? "Skipped" : kept[i] || status?.state === "kept" ? "Kept" : status?.state === "completed" ? "Complete" : status?.state === "in_progress" ? "Generating" : run !== undefined && progress ? "Queued" : null
        const handle = !kept[i] && rows.length - keptCount > 1 && <span className="grip canvas-control" role="button" aria-label={`Move ${called.toLowerCase()} ${i + 1}`} title="Drag to reorder" {...grip(i)}>⋮⋮</span>
        const remove = !kept[i] && rows.length > least && <button type="button" className="iconb canvas-control" aria-label={`Remove ${called.toLowerCase()} ${i + 1}`} title={`Remove ${called.toLowerCase()} ${i + 1}`} onClick={() => {
          bound.write(rows.filter((_, at) => at !== i))
          if (accordion) setExpanded((open) => open === null ? null : open === i ? Math.max(0, Math.min(i, rows.length - 2)) : open > i ? open - 1 : open)
        }}><Icon name="trash" /></button>
        const open = expanded === i
        const body = <div className="beat-body" inert={kept[i]}><Members name={name} group={field} bound={rowBound(i)} view={view} place={`${place}.${i}`} label={`${called} ${i + 1}`} focus={Boolean(focus && open)} /></div>
        const duration = timing ? value[timing.field] ?? timing.default : undefined
        const rawPreview = previewMember && typeof value[previewMember.field] === "string" ? (value[previewMember.field] as string) : ""
        const preview = rawPreview.replace(/\s+/g, " ").trim()
        return <div className={`beat ${accordion ? "beat-accordion" : ""} ${kept[i] ? "beat-kept" : rows.length > least ? "can-go" : ""} ${moving?.from === i ? "moving" : ""} ${moving && moving.to === i && moving.from !== i ? "landing" : ""}`} data-beat-index={i} data-beat-kept={kept[i] || undefined} data-beat-status={status?.state} key={i}>
          {accordion ? <>
            <div className="beat-heading">{handle}<button type="button" className="beat-toggle" aria-label={`${called} ${i + 1}${statusWord ? `, ${statusWord.toLowerCase()}` : ""}`} aria-expanded={open} aria-controls={`${panelId}-${i}`} onClick={() => setExpanded(open ? null : i)}><span className="beat-title"><b>{called} {i + 1}</b>{!open && preview && <span className="beat-preview" title={preview}>· “{preview}”</span>}</span>{statusWord && <span className="beat-status">{statusWord}</span>}{duration != null && <span>{String(duration)} {timing?.unit ?? ""}</span>}<Icon name="forward" /></button>{remove}</div>
            {status && status.state !== "kept" && status.state !== "skipped" && <div className="beat-progress" role="progressbar" aria-label={`${called} ${i + 1} progress`} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(status.completed * 100)}><span style={{ width: `${status.completed * 100}%` }} /></div>}
            <div className="beat-panel" id={`${panelId}-${i}`} data-open={open || undefined} aria-hidden={!open} inert={!open}>{body}</div>
          </> : <>{handle}{body}{remove}</>}
        </div>
      })}
      <div className="beats-last">
        {add}
        {total && <span className="beats-total">Total {total.sum}{total.member.unit ? ` ${total.member.unit}` : ""}</span>}
      </div>
    </div>
  )
}

/** A block of fields inside the box. One that may be absent is added with + and taken out with ×. */
function BlockGroup({ name, field, bound, view, place, label }: Drawn) {
  const present = isRow(bound.value)
  if (!present && !field.required) {
    return (
      <div className="group-block absent" data-field={place}>
        <button type="button" className="add-beat canvas-control" onClick={() => bound.write(newRow(field))}>
          + {field.label}
        </button>
      </div>
    )
  }
  const held: Bound = present ? bound : { ...bound, value: newRow(field) }
  return (
    <div className="group-block" role="group" aria-label={label} data-field={place}>
      <div className="group-head">
        <span className="ctl-name">{field.label}</span>
        {!field.required && (
          <button type="button" className="iconb canvas-control" aria-label={`Remove ${field.label.toLowerCase()}`} title={`Remove ${field.label.toLowerCase()}`} onClick={bound.unset}>
            <Icon name="trash" />
          </button>
        )}
      </div>
      <Members name={name} group={field} bound={held} view={view} place={place} label={label} />
    </div>
  )
}

/** One field, drawn by its type. */
export function FieldControl(props: Drawn & { siblings?: Row }) {
  switch (props.field.type) {
    case "prompt":
    case "words":
      return <TextField {...props} />
    case "group":
      return props.field.list ? <ListGroup {...props} /> : <BlockGroup {...props} />
    case "number":
      return <NumberField {...props} />
    case "choice":
      return <ChoiceField {...props} />
    case "toggle":
      return <ToggleField {...props} />
    case "slot":
      return <SlotField {...props} />
    case "seed":
      return <SeedField {...props} />
    default:
      return null
  }
}

/** A field of the box itself: on its face under its label, beside its name under More, or in the frame. */
export function ControlRow({ name, field, view, focus, named, framed }: { name: string; field: ToolField; view: ElementView; focus: boolean; named: boolean; framed?: boolean }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  const peers = (view.asset?.tool && tools.get(view.asset.tool)?.fields) || []
  return (
    <WhenOff why={whenOff(field, peers, (peer) => store.valueOf(name, peer))}>
      <FieldControl name={name} field={field} bound={topBound(store, name, field.field)} view={view} place={field.field} label={field.label} focus={focus} named={named} block={!framed} framed={framed} />
    </WhenOff>
  )
}

/** A text asset: only its words, which whatever mentions it reads. It has nothing to render, no takes and nothing to approve. */
export function TextAsset({ name, view }: { name: string; view: ElementView }) {
  const store = useCanvasStore()
  return (
    <div className="in-frame">
      <MentionText
        asset={name}
        place="text"
        value={said(store.valueOf(name, "text"))}
        label="Text"
        missing={view.asset?.missing ?? []}
        focus={store.focusing === name}
        onDraft={(words) => store.setDraft(name, "text", words)}
        onSave={() => void store.save(name)}
        onSubmit={() => void store.save(name)}
      />
    </div>
  )
}

/** Render. How far it's got is on the picture. On an approved box it makes one more to look at, and what's approved stays. */
export function RenderButton({ name, view }: { name: string; view: ElementView }) {
  const store = useCanvasStore()
  // An Edit's film is only a moment's work here, and has no run to cancel.
  if (view.asset?.rendering !== undefined) return null
  // Render while it's making queues one more: each take in the row has its own ×. How long it takes where it would go, beside it (cl-1004).
  return (
    <span className="render-at">
      <RenderTime name={name} view={view} />
      <button
        type="button"
        className="run canvas-control"
        aria-label="Render"
        title={view.asset?.pinned ? `Render another ${view.asset.noun}. The approved one stays.` : "Render"}
        onClick={() => store.run(name)}
      >
        <Icon name="play" />
        Render
      </button>
    </span>
  )
}

/** The rows the frame opens one at a time, with its first prompt's section (cl-938): absent outside the frame. */
const Sections = createContext<{ row: number | null; setRow: Dispatch<SetStateAction<number | null>> } | null>(null)

/** What the frame holds while a take is written, as an image's prompt is held over it (cl-938, Paul 11-12): its main text (else its first
 *  slot), and the list of prompts that adds up to it (H3's beats). */
export function framedOf(view: ElementView, fields: ToolField[]): ToolField[] {
  // A picture or a video with no tool asks nothing: its words are a tool's to ask for (Paul, 11-12, cl-933).
  if (!view.hereWords || (!view.asset?.tool && view.asset?.kind !== "text")) return []
  const rows = fields.find((field) => timedList(field) && field.members?.some((member) => member.type === "prompt"))
  const first = mainText(fields) ?? (rows ? undefined : fields.find((field) => field.type === "slot" && !field.hidden))
  return [...(first ? [first] : []), ...(rows ? [rows] : [])]
}

/** Behind what's written, faded, every picture it uses, mentioned or an image input, filling the frame as large as they can (`Spread`, cl-949);
 *  a new set fades in as the writing moves. */
function Backdrop({ name, view, mentions }: { name: string; view: ElementView; mentions: string[] }) {
  const store = useCanvasStore()
  useSignal(store.names)
  const pictures = view.asset ? store.mentionedPictures(name, mentions) : []
  if (!pictures.length) return null
  return (
    <div key={pictures.map((ghost) => ghost.mention).join(" ")} className="backdrop" aria-hidden>
      <Spread pictures={pictures.map((ghost) => ({ key: ghost.mention, sha256: ghost.sha256, shape: ghost.shape, making: ghost.making }))} cardWidth={960} />
    </div>
  )
}

/** The frame being written in, the same for a picture and a video: one prompt fills it; two or more are sections, each opened by its head, one
 *  at a time, with + for another row. Behind them the pictures the section being written mentions; with none being written, all it mentions;
 *  with none mentioned, its take, faded (the media under it). */
export function InFrame({ name, view }: { name: string; view: ElementView }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  const fields = view.asset ? framedOf(view, fieldsOf(view.asset, tools)) : []
  const [first, list] = fields
  const [open, setOpen] = useState<"first" | number | null>(() => (list && first && first.type !== "slot" ? 0 : "first"))
  const [writing, setWriting] = useState<"first" | number | null>(null)
  const panel = useId()
  // A text tool's words as its run writes them, under what it was asked (xs-209).
  const words = useWords(view, makingRun(view))
  if (!fields.length) return null
  const values = (field: ToolField) => store.valueOf(name, field.field)
  const rows = list ? rowsIn(values(list)) : []
  const mentionsOf = (texts: string[]) => [...new Set(texts.flatMap(mentionsIn))]
  const modelKey = enhancedModelKey(view.asset?.tool, store.valueOf(name, "models")) ?? ""
  const enhancedRaw = store.valueOf(name, "enhanced")
  const firstOriginal = first && first.type !== "slot" ? said(values(first)) : ""
  const firstEffective =
    first && first.type !== "slot"
      ? effectivePromptText(firstOriginal, enhancedRaw, modelKey)
      : values(first)
  // What it's made from: Original prompt mentions carried forward alongside active Enhanced prompt,
  // and its pictures given as inputs (cl-949: every one, never one picked).
  const inputs = view.asset ? fieldsOf(view.asset, tools).filter((field) => field.type === "slot").flatMap((field) => textsIn(values(field))) : []
  const firstTexts =
    first && first.type !== "slot"
      ? [...textsIn(firstOriginal), ...(firstEffective !== firstOriginal ? textsIn(firstEffective) : [])]
      : textsIn(firstEffective)
  const written = writing === "first" ? firstTexts : typeof writing === "number" ? textsIn(rows[writing]) : [...firstTexts, ...rows.flatMap(textsIn)]
  const mentions = mentionsOf([...written, ...inputs])
  if (!list) {
    return (
      <div className="in-frame">
        <Backdrop name={name} view={view} mentions={mentions} />
        <ControlRow name={name} field={first} view={view} focus={store.focusing === name} named={false} framed />
        {words !== undefined && <Answer words={words} writing />}
      </div>
    )
  }
  const sectionOf = (target: EventTarget | null): "first" | number | null => {
    const place = (target as Element | null)?.closest?.("[data-field]")?.getAttribute("data-field") ?? ""
    const row = place.match(new RegExp(`^${list.field}\\.(\\d+)`))
    return row ? Number(row[1]) : place === first.field ? "first" : null
  }
  const shut = open !== "first"
  const firstPreview = typeof firstEffective === "string" ? firstEffective.replace(/\s+/g, " ").trim() : ""
  return (
    <Sections.Provider value={{ row: typeof open === "number" ? open : null, setRow: (action) => setOpen((now) => {
      const row = typeof action === "function" ? action(typeof now === "number" ? now : null) : action
      return row ?? (now === "first" ? "first" : null)
    }) }}>
      <div className="in-frame sections canvas-control"
        onFocus={(event: FocusEvent<HTMLDivElement>) => setWriting(sectionOf(event.target))}
        onBlur={(event: FocusEvent<HTMLDivElement>) => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setWriting(null) }}>
        <Backdrop name={name} view={view} mentions={mentions} />
        <div className="frame-sections">
          <div className="beat beat-accordion frame-first" data-section={first.field}>
            <div className="beat-heading">
              <button type="button" className="beat-toggle" aria-expanded={!shut} aria-controls={panel} onClick={() => setOpen(shut ? "first" : null)}><span className="beat-title"><b>{first.label}</b>{shut && firstPreview && <span className="beat-preview" title={firstPreview}>· “{firstPreview}”</span>}</span><Icon name="forward" /></button>
            </div>
            <div className="beat-panel" id={panel} data-open={!shut || undefined} aria-hidden={shut} inert={shut}>
              <div className="beat-body"><ControlRow name={name} field={first} view={view} focus={store.focusing === name && !shut} named={false} framed /></div>
            </div>
          </div>
          <ControlRow name={name} field={list} view={view} focus={store.focusing === name && typeof open === "number"} named={false} framed />
        </div>
      </div>
    </Sections.Provider>
  )
}

const plain = (value: unknown): string => (typeof value === "object" && value !== null ? Object.values(value).map(plain).join(" ") : String(value))

/** What it holds that no field declares: only to see. */
function HeldLine({ field, value }: { field: string; value: unknown }) {
  const text = plain(value)
  return (
    <div className="slide held-line" title={text}>
      <span className="ctl-name">{fieldWords(field)}</span>
      <span className="held-value">{text}</span>
    </div>
  )
}

/** What a box asks and holds in Focus, under its frame (what it's written in is in the frame, InFrame), the same for a picture and a video
 *  (cl-938): every field at once, nothing under More or Advanced (cl-934). What's only a thing to set is grouped, named. */
export function AssetEdit({ name, view, editing, children }: { name: string; view: ElementView; editing: boolean; children?: ReactNode }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  if (!view.asset) return null
  const fields = makes(view) ? fieldsOf(view.asset, tools) : []
  const inFrame = framedOf(view, fields)
  const first = mainText(fields)
  const values = valuesOf(view)
  // The box's own shape is its shape: its corner sets it; megapixels lives in the Focus model bar when composing.
  const { beyond, folded, parameters, shown, hasContent } = partitionAssetEditFields(view, fields, inFrame, values, editing)
  if (!hasContent && !children) return null
  const row = (field: ToolField) => {
    const control = <ControlRow key={field.field} name={name} field={field} view={view} focus={store.focusing === name && field === first} named={folded.includes(field)} />
    return field.type === "group" && field.list ? <section key={field.field} className="focus-parameter-group"><h3>{field.label}</h3>{control}</section> : control
  }
  const cell = (field: ToolField) => <ControlRow key={field.field} name={name} field={field} view={view} focus={false} named />
  return (
    <div className="edit-face focused">
      {editing && shown.length > 0 && <div className="edit-shown">{shown.map(row)}</div>}
      {parameters.length > 0 && <div className="edit-parameters">{parameters.map(cell)}</div>}
      {beyond.map(([field, value]) => <HeldLine key={field} field={field} value={value} />)}
      {children}
    </div>
  )
}

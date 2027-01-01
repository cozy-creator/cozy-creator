import { UpscaleSign } from "./UpscaleSign"
import { type CSSProperties, type MouseEvent, useEffect, useRef } from "react"
import { saveTakesShut } from "../../app/view"
import type { MainFile, Tool } from "../../api/calcifer"
import { Icon } from "../../ui/Icon"
import { useSignal } from "../../ui/signal"
import { AUTO_TOOL_LABEL, isAutoTool } from "../autoRoute"
import type { CarriedFile } from "../CanvasStore"
import { isFramed } from "../cardViewModel"
import { useCanvasStore, useDraftTakes } from "../context"
import { fieldsOf, mainText } from "../controls"
import { useDragScroll } from "../dragScroll"
import type { DraftTake } from "../draftTakes"
import { useHasRoom } from "../FocusColumn"
import { onlyHere } from "../pageFiles"
import { shortFailureSummary } from "../FailedTakePanel"
import { downloadable, Preview, Thumb, usePreview } from "../Media"
import { caretToEnd } from "../MentionText"
import { activeTakeOf, makingShape, shownOf, takeScope, toolName, valuesOf, viewedFailedVersion, watched } from "../shown"
import type { NodeRecord } from "../state"
import { projectNodeTakes } from "../takeOrder"
import { TakeProgress } from "../TakeProgress"
import { chipWords, clock, rowsIn, took, withMentions } from "../text"

type Version = NonNullable<NonNullable<NodeRecord["asset"]>["prefixes"]>[number]

/** A take carried out: it lands as a box of its own, or as `<name.N>` in words. It's picked up from its tile or the big one, and an Edit's from its row, as its big tile is its clips. */
function taken(
  store: ReturnType<typeof useCanvasStore>,
  name: string,
  asset: NonNullable<NodeRecord["asset"]>,
  version: Version & { main: NonNullable<Version["main"]> },
): CarriedFile {
  const description = store.valueOf(name, "description")
  const isCharacter = Boolean(asset.fields?.character)
  return {
    sha256: version.main.sha256,
    field: version.main.field,
    name: `${asset.name}_${version.number}`,
    description: typeof description === "string" ? description : undefined,
    ...(isCharacter ? {} : { from: asset.name, number: version.number }),
    ...(asset.kind === "image" ? { copy: true } : {}),
  }
}

/** A take on the row: a video's preview plays while the pointer rests on it; a version of words, its first ones. */
function TakeThumb({ main, width }: { main: MainFile; width: number }) {
  const { on, hover } = usePreview(main.field === "video" && !onlyHere(main.sha256))
  if (main.field === "text") return <span className="take-words">{main.text ?? ""}</span>
  return (
    <span className="take-thumb" {...hover}>
      <Thumb sha256={main.sha256} cardWidth={width} />
      {on && <Preview sha256={main.sha256} />}
    </span>
  )
}

/** Focuses the in-frame prompt editor when clicking an already-active draft take slot. */
function focusPromptEditor(name: string) {
  const prompt = document.querySelector<HTMLElement>(`.card.here[data-asset="${CSS.escape(name)}"] .in-frame .mention-text`)
  if (prompt) {
    prompt.focus()
    caretToEnd(prompt)
  }
}

/** Human-readable compact tool label for a draft take slot in the takes rail. */
function draftToolLabel(toolId: string | null, tools: Map<string, Tool>): string | undefined {
  if (!toolId) return undefined
  if (isAutoTool(toolId)) return AUTO_TOOL_LABEL
  const found = tools.get(toolId)
  if (found) return toolName(found)
  return toolId.split(/[/\\]/).at(-1) || toolId
}

function truncatePromptPreview(text: string, maxChars = 72): string {
  const flat = text.replace(/\s+/g, " ").trim()
  if (!flat) return ""
  return flat.length <= maxChars ? flat : `${flat.slice(0, maxChars - 1).trimEnd()}…`
}

/** Truncated prompt summary computed directly from an individual draft take's snapshot. */
function draftPromptSummary(
  draft: DraftTake,
  asset: NonNullable<NodeRecord["asset"]>,
  tools: Map<string, Tool>,
): string {
  const effectiveTool = draft.tool ?? asset.tool ?? undefined
  const fields = effectiveTool ? fieldsOf({ ...asset, tool: effectiveTool }, tools) : []
  const primaryField = mainText(fields)
  const rawMainPrompt =
    primaryField && typeof draft.fields[primaryField.field] === "string"
      ? (draft.fields[primaryField.field] as string)
      : ""
  const fallbackBeatPrompt = !rawMainPrompt.trim()
    ? fields
        .filter((field) => field.type === "group" && field.list)
        .flatMap((group) => rowsIn(draft.fields[group.field]))
        .map((row) => {
          const textKey = Object.keys(row).find((key) => typeof row[key] === "string" && (row[key] as string).trim())
          return textKey ? String(row[textKey]) : ""
        })
        .find(Boolean) ?? ""
    : ""
  const words = withMentions(rawMainPrompt || fallbackBeatPrompt).map((part) => (part.mention ? chipWords(part.text.slice(1, -1), fields) : part.text)).join("")
  return truncatePromptPreview(words, 54)
}

/** Folds the takes away, of every box, without unmounting their queue or changing the selected take. */
function RailToggle({ framed }: { framed: boolean }) {
  const store = useCanvasStore()
  const open = !useSignal(store.takesShut)
  const room = useHasRoom(open)
  const label = open ? "Collapse takes" : "Expand takes"
  return <button type="button" className={`${framed ? "tb " : ""}takes-toggle canvas-control`} title={label} aria-label={label}
    aria-expanded={open} data-room={room || undefined} onClick={() => { saveTakesShut(open); store.takesShut.set(open) }}>
    <Icon name={open ? "forward" : "back"} />
  </button>
}

/** Each take or version beside the box in Focus (`cl-1406`, `cl-1854`): a `+ New Take` button at the top, followed by
 *  drafts and queued/making/rendered takes interleaved in true creation chronology (newest first).
 *  A click previews or switches to it; a double tap approves an image. A drag up or down scrolls the column; a drag
 *  any other way carries a rendered take out. */
export function TakesRail({ view, name, width, newTake }: { view: NodeRecord; name: string; width: number; newTake?: () => void }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  const asset = view.asset!
  const list = useDragScroll({
    axis: "y",
    lift(pressed) {
      const from = pressed.closest<HTMLElement>(".take[data-take]")
      const version = from && asset.prefixes?.find((held) => held.number === Number(from.dataset.take))
      return from && version?.main && !onlyHere(version.main.sha256) ? { load: { take: taken(store, name, asset, { ...version, main: version.main }) }, from } : null
    },
  })
  const { look } = takeScope(view)
  const onWords = view.ui.hereWords && !(asset.timeline && !asset.pinned)
  const watch = watched(view)
  // Rendered from its words, what's being made is what's looked at.
  const shown = look ? (view.ui.characterDraft ? null : shownOf(view)) : onWords || watch ? null : shownOf(view)
  const viewedFailed = onWords || watch ? null : viewedFailedVersion(view)
  const { drafts, activeDraftId } = useDraftTakes(name)
  const { items, hasTakes } = projectNodeTakes(view, look ? [] : drafts)
  const canDraft = newTake !== undefined || store.startsTakes(name)
  // Opened on a take far down its row, that take is in sight.
  const rail = useRef<HTMLDivElement>(null)
  useEffect(() => {
    rail.current?.querySelector(".take.on")?.scrollIntoView({ block: "nearest" })
  }, [view.id, hasTakes])
  if (!hasTakes) return null
  const isImage = asset.kind === "image"
  const isVideo = asset.kind === "video"
  const hasMediaRail = isImage || isVideo
  // Responsive media preview ratio (Owner decision 2026-12-18): CSS `--take-tile-h` and `--take-ratio`
  // keep video previews compact and scale both image and video tiles smoothly across window sizes.
  const clampRatio = (ratio: number) =>
    Math.max(isVideo ? 0.5 : 0.45, Math.min(2.4, Number.isFinite(ratio) && ratio > 0 ? ratio : isVideo ? 16 / 9 : 1.5))
  const tileOf = (ratio: number): CSSProperties & Record<`--${string}`, string> => ({
    "--take-ratio": clampRatio(ratio).toFixed(4),
  })
  const isPortraitRatio = (ratio: number) => clampRatio(ratio) < 0.85
  let measured: MainFile | undefined
  for (const item of items) {
    if (item.kind === "version" && item.version.main?.width && item.version.main.height) {
      measured = item.version.main
      break
    }
  }
  const defaultMediaRatio = isVideo ? 16 / 9 : 1.5
  const comingRatio = hasMediaRail
    ? makingShape(view) ?? (measured ? measured.width! / measured.height! : defaultMediaRatio)
    : undefined
  const comingTile = comingRatio !== undefined ? tileOf(comingRatio) : undefined
  const comingPortrait = comingRatio !== undefined && isPortraitRatio(comingRatio)
  const hasNonDraftTakes = Boolean(items.some((item) => item.kind !== "draft") || asset.sha256)
  const pick = (number: number) => {
    store.pickTake(name, number)
    if (watch) store.clearWatch(name)
  }
  const framed = isFramed(asset)
  const menuOf = (event: MouseEvent, number: number) => {
    event.preventDefault()
    event.stopPropagation()
    store.menu.set({ name, x: event.clientX, y: event.clientY, number })
  }
  const selectDraft = (draftId: string) => {
    if (Boolean(onWords) && !watch && activeDraftId === draftId) {
      focusPromptEditor(name)
      return
    }
    store.selectDraftTake(name, draftId)
  }
  const rowEntryClass = `${hasMediaRail ? "media-version-entry" : ""} ${isImage ? "image-version-entry" : ""}`.trim()
  return (
    <>
    <RailToggle framed={framed} />
    {/* What's right-clicked here is a tile, never the take in view: one without a menu has none. */}
    <div aria-label="Takes" ref={list} onContextMenu={framed ? (event) => { event.preventDefault(); event.stopPropagation() } : undefined} className={`here-side ${isImage ? "image-history" : ""} ${isVideo ? "video-history" : ""} ${hasMediaRail ? "media-history" : ""} canvas-control`}>
      <div ref={rail} className="takes canvas-control">
        {canDraft && (
          <button
            type="button"
            className="take-new-btn canvas-control"
            data-new-take-btn="true"
            aria-label="New Take"
            title="Create a new draft take copying the newest take"
            onClick={() => newTake ? newTake() : store.startTake(name)}
          >
            <Icon name="plus" />
            <span>New Take</span>
          </button>
        )}
        {items.map((item) => {
          if (item.kind === "draft") {
            const { draft } = item
            const isSelected = Boolean(onWords) && !watch && activeDraftId === draft.id
            // The open one is what the box says: its own copy is from when it was last written here.
            const says = activeDraftId === draft.id ? { ...draft, tool: asset.tool ?? null, fields: valuesOf(view) } : draft
            const summary = draftPromptSummary(says, asset, tools)
            const toolLabel = draftToolLabel(says.tool ?? asset.tool ?? null, tools)
            const canDiscard = drafts.length > 1 || hasNonDraftTakes
            const versionTag = `v${draft.number}`
            return (
              <span
                key={`draft:${draft.id}`}
                className={`take-at take-draft-entry ${rowEntryClass}`}
                data-draft-entry={draft.id}
              >
                {hasMediaRail && (
                  <span className={`variant-number draft ${isSelected ? "on" : ""}`} aria-hidden="true">
                    {versionTag}
                  </span>
                )}
                <button
                  type="button"
                  className={`take take-draft ${isSelected ? "on" : ""}`}
                  data-take-draft="true"
                  data-draft-id={draft.id}
                  data-draft-number={draft.number}
                  data-take-number={draft.number}
                  aria-label={`${versionTag} Draft`}
                  aria-pressed={isSelected}
                  title={[`${versionTag} · Draft`, toolLabel, summary].filter(Boolean).join(" · ")}
                  onClick={() => selectDraft(draft.id)}
                >
                  <span className="take-draft-head">
                    <span className="take-draft-title">{hasMediaRail ? "Draft" : `${versionTag} · Draft`}</span>
                    {toolLabel && <span className="take-draft-tool">{toolLabel}</span>}
                  </span>
                  {summary ? (
                    <span className="take-draft-summary">{summary}</span>
                  ) : (
                    <span className="take-draft-empty">Empty prompt</span>
                  )}
                </button>
                {canDiscard ? (
                  <button
                    type="button"
                    className="take-off take-draft-close"
                    data-draft-discard={draft.id}
                    aria-label={`Discard ${versionTag} Draft`}
                    title={`Discard ${versionTag} Draft`}
                    onClick={() => store.discardDraftTake(name, draft.id)}
                  >
                    <Icon name="close" />
                  </button>
                ) : hasMediaRail ? (
                  <span className="take-draft-spacer" aria-hidden="true" />
                ) : null}
              </span>
            )
          }
          if (item.kind === "waiting") {
            const takeLabel = `v${item.number}`
            return (
              <span key="waiting" className={`take-at ${rowEntryClass}`}>
                {hasMediaRail && <span className="variant-number making" aria-hidden="true">{takeLabel}</span>}
                <button
                  type="button"
                  className="take making"
                  data-take-number={item.number}
                  data-portrait={comingPortrait ? "true" : undefined}
                  aria-label={`${asset.noun} ${item.number}, queued`}
                  title={`${takeLabel} · Queued`}
                  style={comingTile}
                >
                  <TakeProgress view={view} />
                </button>
                <button type="button" className="take-off" aria-label="Cancel what's queued" title="Cancel what's queued" onClick={() => {
                  const target = activeTakeOf(view)
                  if (target) store.cancelTake(name, target)
                  else store.cancelRender(name)
                }}>
                  <Icon name="close" />
                </button>
              </span>
            )
          }
          if (item.kind === "pending") {
            const { take } = item
            const takeLabel = `v${item.number}`
            const runTitle = take.run !== undefined ? `Run ${store.runName(take.run)}` : "Queued"
            return (
              <span key={`pending:${take.id}`} className={`take-at ${rowEntryClass}`}>
                {hasMediaRail && <span className="variant-number making" aria-hidden="true">{takeLabel}</span>}
                <button
                  type="button"
                  className={`take making ${watch?.id === take.id ? "on" : ""}`}
                  data-take-id={take.id}
                  data-take-number={item.number}
                  data-run={take.run}
                  data-portrait={comingPortrait ? "true" : undefined}
                  aria-label={`${asset.noun} ${item.number}, ${runTitle.toLowerCase()}`}
                  title={`${takeLabel} · ${runTitle}`}
                  style={comingTile}
                  onClick={() => store.watchTake(name, take.id)}
                >
                  <TakeProgress view={view} run={take.run} />
                </button>
                <button type="button" className="take-off" aria-label={take.run !== undefined ? `Cancel run ${store.runName(take.run)}` : "Cancel what's queued"} title={take.run !== undefined ? `Cancel run ${store.runName(take.run)}` : "Cancel this take"} onClick={() => store.cancelTake(name, take)}>
                  <Icon name="close" />
                </button>
              </span>
            )
          }
          if (item.kind === "making") {
            const { run } = item
            const takeLabel = `v${item.number}`
            const runTitle = `Run ${store.runName(run)}`
            return (
              <span key={`making:${run}`} className={`take-at ${rowEntryClass}`}>
                {hasMediaRail && <span className="variant-number making" aria-hidden="true">{takeLabel}</span>}
                <button
                  type="button"
                  className="take making"
                  data-take-number={item.number}
                  data-run={run}
                  data-portrait={comingPortrait ? "true" : undefined}
                  aria-label={`${asset.noun} ${item.number}, ${runTitle.toLowerCase()}`}
                  title={`${takeLabel} · ${runTitle}`}
                  style={comingTile}
                >
                  <TakeProgress view={view} run={run} />
                </button>
                <button type="button" className="take-off" aria-label={`Cancel run ${store.runName(run)}`} title={`Cancel run ${store.runName(run)}`} onClick={() => store.cancelTake(name, { id: "", run })}>
                  <Icon name="close" />
                </button>
              </span>
            )
          }
          const { version } = item
          if (version.failure) {
            const isFailedSelected = viewedFailed?.number === version.number
            const summary = shortFailureSummary(asset.name, version.failure)
            return (
              <span key={`version:${version.number}`} className={`take-at ${rowEntryClass}`}>
                {hasMediaRail && <span className="variant-number failed" aria-hidden="true">v{version.number}</span>}
                <button
                  type="button"
                  className={`take failed ${isFailedSelected ? "on" : ""}`}
                  aria-label={`${asset.noun} ${version.number} failed: ${summary}`}
                  aria-pressed={isFailedSelected}
                  title={[`${asset.noun} ${version.number}`, "failed", summary, version.run != null ? `Run ${store.runName(version.run)}` : ""].filter(Boolean).join(" · ")}
                  data-take={version.number}
                  data-take-id={version.id || undefined}
                  data-failed="true"
                  style={hasMediaRail ? (comingTile ?? tileOf(defaultMediaRatio)) : undefined}
                  onClick={() => pick(version.number)}
                  onContextMenu={framed ? (event) => menuOf(event, version.number) : undefined}
                >
                  <span className="take-failed-body">
                    <span className="take-failed-head">
                      <Icon name="warning" />
                      <span>Failed</span>
                      {!hasMediaRail && <span className="take-failed-version">v{version.number}</span>}
                    </span>
                    <span className="take-failed-summary">{summary}</span>
                  </span>
                </button>
                <button type="button" className="take-off" aria-label={`Discard ${asset.noun} ${version.number}`} title={`Discard ${asset.noun} ${version.number}`} onClick={() => store.discardTake(name, version.number)}>
                  <Icon name="trash" />
                </button>
              </span>
            )
          }
          const approved = look ? Boolean(version.id && version.id === look.approved) : asset.pinned && version.number === asset.approved
          const versionRatio = version.main?.width && version.main.height ? version.main.width / version.main.height : defaultMediaRatio
          return (
            <span key={`version:${version.number}`} className={`take-at ${rowEntryClass}`}>
              {hasMediaRail && <span className="variant-number" aria-hidden="true">v{version.number}</span>}
              <button
                type="button"
                className={`take ${shown?.number === version.number ? "on" : ""} ${approved ? "approved" : ""} ${view.ui.slid === version.number ? "fresh" : ""}`}
                aria-label={`${asset.noun} ${version.number}`}
                aria-pressed={shown?.number === version.number}
                aria-current={approved ? "true" : undefined}
                title={[`${asset.noun} ${version.number}`, version.execution_ms ? took(version.execution_ms) : "", version.pickup ? `picked up from ${version.pickup.take.slice(1, -1)} at frame ${version.pickup.out_frame}` : "", approved ? "approved" : "", asset.unseen?.includes(version.number) ? "not looked at yet" : ""].filter(Boolean).join(", ")}
                data-take={version.number}
                data-take-id={version.id || undefined}
                data-portrait={hasMediaRail && isPortraitRatio(versionRatio) ? "true" : undefined}
                style={hasMediaRail ? tileOf(versionRatio) : undefined}
                onClick={() => pick(version.number)}
                onDoubleClick={() => store.toggleApproved(name, version.number)}
                onContextMenu={(event) => {
                  if (!framed && (!version.main || !downloadable(version.main))) return
                  menuOf(event, version.number)
                }}
              >
                {version.main && !version.main.absent ? (
                  <TakeThumb main={version.main} width={width} />
                ) : null}
                {/* Cuts of one film often begin alike: their lengths tell them apart. */}
                {asset.timeline && version.main?.duration_ms ? <span className="tl-lasts">{clock(version.main.duration_ms)}</span> : null}
                {asset.unseen?.includes(version.number) && <span className="take-unseen" role="img" aria-label="Not looked at yet" />}
              </button>
              <UpscaleSign name={name} take={version} />
              <button type="button" className="take-off" aria-label={`Discard ${asset.noun} ${version.number}`} title={`Discard ${asset.noun} ${version.number}`} onClick={() => store.discardTake(name, version.number)}>
                <Icon name="trash" />
              </button>
            </span>
          )
        })}
      </div>
    </div>
    </>
  )
}

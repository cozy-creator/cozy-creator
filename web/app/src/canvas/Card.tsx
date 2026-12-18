import { type CSSProperties, type MouseEvent, memo, type PointerEvent, useEffect, useRef, useState, useSyncExternalStore } from "react"
import { createPortal } from "react-dom"
import type { MainFile, Tool, ToolField } from "../api/calcifer"
import { Icon } from "../ui/Icon"
import { say } from "../ui/notes"
import { useSignal } from "../ui/signal"
import { AssetEdit, InFrame, RenderButton, TextAsset } from "./AssetEdit"
import type { CarriedFile } from "./CanvasStore"
import { AUTO_TOOL_LABEL, isAutoTool } from "./autoRoute"
import type { DraftTake } from "./draftTakes"
import { isRenderAsked, landedOf, type NodeRecord, placingOf } from "./state"
import { carryOnMove } from "./carry"
import { useCanvasStore, useDraftTakes, useElement } from "./context"
import { fieldsOf, mainText, shapeNear } from "./controls"
import { useDragScroll } from "./dragScroll"
import { effectivePromptText, getEnhancedEntry, truncatePromptPreview } from "./enhancedPrompts"
import { downloadable, Media, Preview, Thumb, usePreview } from "./Media"
import { caretToEnd } from "./MentionText"
import { ratioWords } from "./ratios"
import { compactAutoFrom } from "./board/presentation"
import { enhancedModelKey } from "./rewrite"
import { rewriteStore } from "./rewriteStore"
import { ContinueFrom, LeadIn, Segments, VideoTransport } from "./Segments"
import { aspectOf, bodyWidth, faceOf, madeHere, makes, makingShape, paints, ratioOf, reshapes, shownOf, takingOf, toolName, valuesOf, viewedFailedVersion, watched, widthFor } from "./shown"
import { chipWords, noHash, piecesOf, rowsIn, took } from "./text"
import { VideoEditor } from "./timeline/VideoEditor"
import { ToolLine } from "./ToolLine"
import { TakeDetails, useNodeTake } from "./TakeDetails"
import { canHaveTakeDetails } from "./takeDetailsData"
import { FocusFrame, type FocusResizeStage, useFocusResize } from "./FocusFrame"
import { FocusReferences } from "./FocusReferences"
import { CropOverlay } from "./CropOverlay"
import { computeCropScrims, computeOutpaintStrips, type CropRect, framePixelAspect, framePixels as computeFramePixels, isIdentityCrop, isOutpaintRect, parseEditFrame } from "./cropMath"
import { buildApplyEditFramePatch, collectFocusReferences } from "./referenceColumn"
import { computeCenterFitResize, ratioBoundsOf } from "./focusResizeMath"
import { CloseInPlace, RenderOnNew, useClosesInPlace } from "./RenderOnNew"
import { SlowNotice } from "./RenderTime"
import { canDraftNewTake, orderTakes, shouldShowTakesRail } from "./takeOrder"
import { TakeProgress } from "./TakeProgress"
import { FailedTakePanel, shortFailureSummary } from "./FailedTakePanel"

/** How wide a picture is asked for while the canvas is drawn in on it. */
const HERE_THUMB = 960

function kindOf(view: NodeRecord): string {
  if (placingOf(view) || landedOf(view)) return "file"
  const asset = view.asset
  if (!asset) return ""
  if (madeHere(asset.tool)) return asset.kind === "video" ? "edit" : "frame"
  if (asset.field && !asset.tool) return asset.kind
  return asset.kind === "video" ? "shot" : asset.kind
}

/** A button on a card does its one thing, and a field takes the click: neither selects it. Only those: a click on the card's panels
 *  (its fields, its takes) goes on up, as a drawer open beside it closes on a click that began outside it (Paul's click-off rule). */
export function buttonsOnly(event: MouseEvent) {
  if ((event.target as Element).closest("button, input, textarea, select, .mention-text")) event.stopPropagation()
}

type Version = NonNullable<NonNullable<NodeRecord["asset"]>["prefixes"]>[number]

/** A take carried out: it lands as a box of its own, or as `<name.N>` in words. It's picked up from its tile or the big one, and an Edit's from its row, as its big tile is its clips. */
function taken(store: ReturnType<typeof useCanvasStore>, name: string, asset: NonNullable<NodeRecord["asset"]>, version: Version & { main: NonNullable<Version["main"]> }): CarriedFile {
  const description = store.valueOf(name, "description")
  return { sha256: version.main.sha256, field: version.main.field, name: `${asset.name}_${version.number}`, description: typeof description === "string" ? description : undefined, from: asset.name, number: version.number, ...(asset.kind === "image" ? { copy: true } : {}) }
}

/** The take shown, as words mention it: `<Kyogre_3.2>`, its one name. A click copies it; dragged onto a box or into a prompt it's a mention,
 *  as a box dragged is. */
function TakeName({ view }: { view: NodeRecord }) {
  const number = shownOf(view)?.number
  if (!view.asset || number === undefined) return null
  const name = `${view.localName}.${number}`
  return (
    <div className="take-name">
      <button
        type="button"
        className="chip canvas-control"
        title={`Copy <${name}>`}
        onPointerDown={(event) => carryOnMove(event.nativeEvent, { name }, event.currentTarget)}
        onClick={() => void navigator.clipboard?.writeText(`<${name}>`).then(() => say(`Copied <${name}>`), () => say(`<${name}>`))}
      >
        {chipWords(name)}
      </button>
    </div>
  )
}

/** A take on the row: a video's preview plays while the pointer rests on it; a version of words, its first ones. */
function TakeThumb({ main, width, onShown }: { main: MainFile; width: number; onShown?: () => void }) {
  const { on, hover } = usePreview(main.field === "video")
  if (main.field === "text") return <span className="take-words">{main.text ?? ""}</span>
  return (
    <span className="take-thumb" {...hover}>
      <Thumb sha256={main.sha256} cardWidth={width} onShown={onShown} />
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

/** Truncated prompt summary computed directly from an individual draft take's snapshot. */
function draftPromptSummary(
  draft: DraftTake,
  asset: NonNullable<NodeRecord["asset"]>,
  tools: Map<string, Tool>,
  isLiveDraft: boolean,
): string {
  const effectiveTool = draft.tool ?? asset.tool ?? undefined
  const fields = effectiveTool ? fieldsOf({ ...asset, tool: effectiveTool }, tools) : []
  const primaryField = mainText(fields)
  const rawMainPrompt =
    primaryField && typeof draft.fields[primaryField.field] === "string"
      ? (draft.fields[primaryField.field] as string)
      : ""
  const modelKey = effectiveTool ? (enhancedModelKey(effectiveTool, draft.fields.models) ?? "") : ""
  let activePrompt = ""
  if (primaryField) {
    if (isLiveDraft) {
      activePrompt = effectivePromptText(rawMainPrompt, draft.fields.enhanced, modelKey, asset.basis)
    } else {
      const entry = getEnhancedEntry(draft.fields.enhanced, modelKey)
      activePrompt = entry?.active && entry.prompt?.trim() ? entry.prompt : rawMainPrompt
    }
  }
  const fallbackBeatPrompt = !activePrompt.trim()
    ? fields
        .filter((field) => field.type === "group" && field.list)
        .flatMap((group) => rowsIn(draft.fields[group.field]))
        .map((row) => {
          const textKey = Object.keys(row).find((key) => typeof row[key] === "string" && (row[key] as string).trim())
          return textKey ? String(row[textKey]) : ""
        })
        .find(Boolean) ?? ""
    : ""
  return truncatePromptPreview(activePrompt || fallbackBeatPrompt, 54)
}

/** In Focus, on the title row's flex layout, the same for every tool: Crop / Edit Frame and Render, never hidden while a take renders. */
function FocusActions({ view, name, canCrop, cropping, editMode, onToggleCrop, actionsSlot }: { view: NodeRecord; name: string; canCrop?: boolean; cropping?: boolean; editMode?: boolean; onToggleCrop?: () => void; actionsSlot?: HTMLDivElement | null }) {
  const store = useCanvasStore()
  const hasTool = Boolean(view.asset?.tool)
  const attachedTo = view.ui.attachedTo
  if (!hasTool && !canCrop && !attachedTo) return null
  if (!actionsSlot) return null
  const content = (
    <div className="focus-actions canvas-control">
      {attachedTo && (
        <span className="focus-attach-pill">
          Attached to {attachedTo}
          <button
            type="button"
            className="focus-detach"
            title={`Detach from ${attachedTo}`}
            onClick={() => store.detachNote(name)}
          >
            Detach
          </button>
        </span>
      )}
      {canCrop && onToggleCrop && (
        <button
          type="button"
          className={`tb focus-crop ${cropping ? "on" : ""}`}
          aria-label={cropping ? (editMode ? "Exit edit frame" : "Exit crop mode") : editMode ? "Edit frame: crop or outpaint" : hasTool ? "Crop or outpaint image" : "Crop image"}
          aria-pressed={Boolean(cropping)}
          title={cropping ? "Exit frame editor (Esc)" : editMode ? "Crop, outpaint, or reposition original image" : hasTool ? "Crop or outpaint frame" : "Crop image"}
          onClick={onToggleCrop}
        >
          <Icon name="crop" />
          {editMode ? "Edit Frame" : "Crop"}
        </button>
      )}
      {hasTool && <RenderButton name={name} view={view} />}
    </div>
  )
  return createPortal(content, actionsSlot)
}

/** Each take or version beside the box in Focus (`cl-1406`): a `+ New Take` button at the top, followed by
 *  independent non-rendering draft take slots and then queued/making/rendered takes strictly newest-queued first.
 *  A click previews or switches to it; a double tap approves an image. A drag up or down scrolls the column; a drag
 *  any other way carries a rendered take out. */
function Takes({ view, name, width }: { view: NodeRecord; name: string; width: number }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  const asset = view.asset!
  const projectId = store.projectId ?? ""
  const nodeId = store.idOf(name) ?? name
  // Subscribe to per-draft prompt enhancement updates so each draft slot's spinner stays live even when inactive.
  useSyncExternalStore(rewriteStore.subscribe, rewriteStore.getRevision)
  const list = useDragScroll({
    axis: "y",
    lift(pressed) {
      const from = pressed.closest<HTMLElement>(".take[data-take]")
      const version = from && asset.prefixes?.find((held) => held.number === Number(from.dataset.take))
      return from && version?.main ? { load: { take: taken(store, name, asset, { ...version, main: version.main }) }, from } : null
    },
  })
  const onWords = view.ui.hereWords && !(asset.timeline && !asset.pinned)
  const watch = watched(view)
  // Rendered from its words, what's being made is what's looked at.
  const shown = onWords || watch ? null : shownOf(view)
  const viewedFailed = onWords || watch ? null : viewedFailedVersion(view)
  // Each take on its way by its id, from the click to its version (cl-945); a run no take names, and what's asked with no take named
  // (what a box reads, before Calcifer lists it), merged with completed versions in strict newest-queued order.
  const pending = takingOf(view)
  const making = (asset.making ?? []).filter((run) => !pending.some((take) => take.run === run))
  const waiting = !pending.length && !making.length && (view.ui.queued || isRenderAsked(view))
  const minNumber = Math.max(view.ui.maxVersionSeen ?? 0, asset.version ?? 0, asset.approved ?? 0)
  const { drafts, activeDraftId } = useDraftTakes(name)
  const items = orderTakes({ waiting, pending, making, versions: asset.prefixes ?? [], minNumber, drafts })
  const canDraft = canDraftNewTake(asset)
  if (!shouldShowTakesRail(view, drafts.length)) return null
  const isImage = asset.kind === "image"
  const isVideo = asset.kind === "video"
  const hasMediaRail = isImage || isVideo
  // Responsive media preview ratio (Owner decision 2026-12-18): CSS `--take-tile-h` and `--take-ratio`
  // keep video previews compact and scale both image and video tiles smoothly across window sizes.
  const clampRatio = (ratio: number) => Math.max(isVideo ? 0.5 : 0.45, Math.min(2.4, Number.isFinite(ratio) && ratio > 0 ? ratio : isVideo ? 16 / 9 : 1.5))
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
  const hasNonDraftTakes = Boolean(items.some((item) => item.kind !== "draft") || asset.sha256 || view.ui.joining)
  const pick = (number: number) => {
    store.pickTake(name, number)
    if (watch) store.clearWatch(name)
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
    <div ref={list} className={`here-side ${isImage ? "image-history" : ""} ${isVideo ? "video-history" : ""} ${hasMediaRail ? "media-history" : ""} canvas-control`}>
    <div className="takes canvas-control">
      {canDraft && (
        <button
          type="button"
          className="take-new-btn canvas-control"
          data-new-take-btn="true"
          aria-label="New Take"
          title="Create a new draft take copying the newest take"
          onClick={() => void store.newDraftTake(name)}
        >
          <Icon name="plus" />
          <span>New Take</span>
        </button>
      )}
      {items.map((item) => {
        if (item.kind === "draft") {
          const { draft } = item
          const isSelected = Boolean(onWords) && !watch && activeDraftId === draft.id
          const effectiveTool = draft.tool ?? asset.tool ?? undefined
          const modelKey = effectiveTool ? (enhancedModelKey(effectiveTool, draft.fields.models) ?? "") : ""
          const rewriting = Boolean(projectId && rewriteStore.isDraftRewriting(projectId, nodeId, draft.id, modelKey || undefined))
          const pendingRender = Boolean(draft.pendingRender && rewriting)
          const summary = draftPromptSummary(draft, asset, tools, isSelected)
          const toolLabel = draftToolLabel(draft.tool ?? asset.tool ?? null, tools)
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
                className={`take take-draft ${isSelected ? "on" : ""} ${rewriting ? "rewriting" : ""} ${pendingRender ? "pending-render" : ""}`}
                data-take-draft="true"
                data-draft-id={draft.id}
                data-draft-number={draft.number}
                data-take-number={draft.number}
                data-rewriting={rewriting ? "true" : undefined}
                data-pending-render={pendingRender ? "true" : undefined}
                aria-label={
                  pendingRender
                    ? `${versionTag} Draft (enhancing then rendering)`
                    : rewriting
                      ? `${versionTag} Draft (enhancing prompt)`
                      : `${versionTag} Draft`
                }
                aria-pressed={isSelected}
                title={[
                  `${versionTag} · Draft`,
                  toolLabel,
                  pendingRender ? "Enhancing prompt — queued to render automatically" : rewriting ? "Enhancing prompt…" : summary,
                ]
                  .filter(Boolean)
                  .join(" · ")}
                onClick={() => selectDraft(draft.id)}
              >
                <span className="take-draft-head">
                  <span className="take-draft-title">{hasMediaRail ? "Draft" : `${versionTag} · Draft`}</span>
                  {toolLabel && <span className="take-draft-tool">{toolLabel}</span>}
                </span>
                {pendingRender ? (
                  <span className="take-draft-status pending-render" role="status">
                    <span className="take-draft-spinner" aria-hidden="true" />
                    <span>Enhancing → Render</span>
                  </span>
                ) : rewriting ? (
                  <span className="take-draft-status rewriting" role="status">
                    <span className="take-draft-spinner" aria-hidden="true" />
                    <span>Enhancing…</span>
                  </span>
                ) : summary ? (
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
          const takeLabel = item.number !== undefined ? `v${item.number}` : undefined
          return (
            <span key="waiting" className={`take-at ${rowEntryClass}`}>
              {hasMediaRail && <span className="variant-number making" aria-hidden="true">{takeLabel ?? ""}</span>}
              <button
                type="button"
                className="take making"
                data-take-number={item.number}
                data-portrait={comingPortrait ? "true" : undefined}
                aria-label={item.number !== undefined ? `${asset.noun} ${item.number}, queued` : "Queued"}
                title={takeLabel ? `${takeLabel} · Queued` : "Queued"}
                style={comingTile}
              >
                <TakeProgress view={view} />
              </button>
              <button type="button" className="take-off" aria-label="Cancel what's queued" title="Cancel what's queued" onClick={() => store.cancelRender(name)}>
                <Icon name="close" />
              </button>
            </span>
          )
        }
        if (item.kind === "pending") {
          const { take } = item
          const takeLabel = item.number !== undefined ? `v${item.number}` : undefined
          const runTitle = take.run !== undefined ? `Run ${store.runName(take.run)}` : "Queued"
          return (
            <span key={`pending:${take.id}`} className={`take-at ${rowEntryClass}`}>
              {hasMediaRail && <span className="variant-number making" aria-hidden="true">{takeLabel ?? ""}</span>}
              <button
                type="button"
                className={`take making ${watch?.id === take.id ? "on" : ""}`}
                data-take-id={take.id}
                data-take-number={item.number}
                data-run={take.run}
                data-portrait={comingPortrait ? "true" : undefined}
                aria-label={item.number !== undefined ? `${asset.noun} ${item.number}, ${runTitle.toLowerCase()}` : runTitle}
                title={takeLabel ? `${takeLabel} · ${runTitle}` : runTitle}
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
          const takeLabel = item.number !== undefined ? `v${item.number}` : undefined
          const runTitle = `Run ${store.runName(run)}`
          return (
            <span key={`making:${run}`} className={`take-at ${rowEntryClass}`}>
              {hasMediaRail && <span className="variant-number making" aria-hidden="true">{takeLabel ?? ""}</span>}
              <button
                type="button"
                className="take making"
                data-take-number={item.number}
                data-run={run}
                data-portrait={comingPortrait ? "true" : undefined}
                aria-label={item.number !== undefined ? `${asset.noun} ${item.number}, ${runTitle.toLowerCase()}` : runTitle}
                title={takeLabel ? `${takeLabel} · ${runTitle}` : runTitle}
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
        const versionRatio = version.main?.width && version.main.height ? version.main.width / version.main.height : defaultMediaRatio
        return (
          <span key={`version:${version.number}`} className={`take-at ${rowEntryClass}`}>
            {hasMediaRail && <span className="variant-number" aria-hidden="true">v{version.number}</span>}
            <button
              type="button"
              className={`take ${shown?.number === version.number ? "on" : ""} ${asset.pinned && version.number === asset.approved ? "approved" : ""} ${view.ui.slid === version.number ? "fresh" : ""}`}
              aria-label={`${asset.noun} ${version.number}`}
              aria-pressed={shown?.number === version.number}
              aria-current={asset.pinned && version.number === asset.approved ? "true" : undefined}
              title={[`${asset.noun} ${version.number}`, version.execution_ms ? took(version.execution_ms) : "", version.pickup ? `picked up from ${version.pickup.take.slice(1, -1)} at frame ${version.pickup.out_frame}` : "", version.number === asset.approved ? "approved" : "", asset.unseen?.includes(version.number) ? "not looked at yet" : ""].filter(Boolean).join(", ")}
              data-take={version.number}
              data-take-id={version.id || undefined}
              data-portrait={hasMediaRail && isPortraitRatio(versionRatio) ? "true" : undefined}
              style={hasMediaRail ? tileOf(versionRatio) : undefined}
              onClick={() => pick(version.number)}
              onDoubleClick={() => store.toggleApproved(name, version.number)}
              onContextMenu={(event) => {
                if (!version.main || !downloadable(version.main)) return
                event.preventDefault()
                event.stopPropagation()
                store.menu.set({ name, x: event.clientX, y: event.clientY, number: version.number })
              }}
            >
              {version.main && !version.main.absent ? (
                <TakeThumb main={version.main} width={width} />
              ) : null}
              {asset.unseen?.includes(version.number) && <span className="take-unseen" role="img" aria-label="Not looked at yet" />}
            </button>
            <button type="button" className="take-off" aria-label={`Discard ${asset.noun} ${version.number}`} title={`Discard ${asset.noun} ${version.number}`} onClick={() => store.discardTake(name, version.number)}>
              <Icon name="trash" />
            </button>
          </span>
        )
      })}
      {Array.from({ length: view.ui.joining ?? 0 }, (_, i) => (
        <span key={i} className="take making">
          …
        </span>
      ))}
    </div>
    </div>
  )
}

/** The rows of a group that adds up, each as wide as it lasts, or a cut's pieces. Read only: a row goes to the box's words, a piece plays from there. */
function Bar({ view, name }: { view: NodeRecord; name: string }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  const group = view.asset && fieldsOf(view.asset, tools).find((field) => field.type === "group" && field.members?.some((member) => member.total))
  const total = group?.members?.find((member) => member.total)
  const rows = group ? rowsIn(valuesOf(view)[group.field]) : []
  if (total && rows.length) {
    const lasts = (row: Record<string, unknown>) => Number(row[total.field]) || Number(total.default) || 1
    return (
      <div className="beats">
        {rows.map((row, i) => (
          <button key={i} type="button" className="canvas-control" style={{ flexGrow: lasts(row) }} onClick={() => store.patchUi(name, { hereWords: true })}>
            {lasts(row)}
            {total.unit ?? ""}
          </button>
        ))}
      </div>
    )
  }
  const pieces = piecesOf(valuesOf(view))
  if (!pieces.length) return null
  const lasts = pieces.map((piece) => {
    const held = store.get(piece)
    return (held && shownOf(held)?.duration_ms) || 0
  })
  return (
    <div className="beats">
      {pieces.map((piece, i) => (
        <button
          key={i}
          type="button"
          className="canvas-control"
          style={{ flexGrow: lasts[i] || 1 }}
          title={piece}
          onClick={() => store.seek(name, lasts.slice(0, i).reduce((sum, ms) => sum + ms, 0) / 1000)}
        >
          {piece}
        </button>
      ))}
    </div>
  )
}

function Act({ label, onClick, opens, box }: { label: string; onClick: () => void; opens?: boolean; box?: string }) {
  return (
    <button type="button" className="act canvas-control" aria-expanded={opens} data-box={box} onClick={onClick}>
      {label}
    </button>
  )
}

/** Waiting for a machine, Render on a new rental opened under it: the product chosen, its price for this render, agreed in place (cl-1066).
 *  Closes on its ✕, Escape, or a click whose press began outside it and its opener. */
function WaitsNotice({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  const own = useRef<HTMLDivElement>(null)
  const open = Boolean(view.ui.waiting && view.ui.newOpen)
  const close = () => store.patchUi(name, { newOpen: undefined })
  useClosesInPlace(open, (element) => Boolean(own.current?.contains(element) || element.closest(".act[data-box]")?.getAttribute("data-box") === name), close)
  if (!open) return null
  return (
    <div ref={own} className="status new-notice canvas-control" role="group" aria-label="Render on a new rental">
      <RenderOnNew name={name} waiting={view.ui.waiting} onDone={close} />
      <CloseInPlace onClose={close} />
    </div>
  )
}

function usdPerHour(micros: number): string {
  return `$${(micros / 1_000_000).toFixed(2)}/h`
}

/** What it says under its media: how far an import or a run is, and what's wrong and what to do about it. Never a hash. */
function Status({ view, name }: { view: NodeRecord; name: string }) {
  const store = useCanvasStore()
  const will = store.nameWillBe(name)
  if (will) return <div className="status">Will be {will}</div>
  const asset = view.asset
  if (!asset) return null
  if (view.ui.waiting) {
    return (
      <>
        <div className="status mak">
          Waits for a machine <Act label="Machines" onClick={store.ports.askMachine} />{" "}
          <Act label="Render on a new rental" opens={Boolean(view.ui.newOpen)} box={name} onClick={() => store.patchUi(name, { newOpen: !view.ui.newOpen || undefined })} />
        </div>
        <WaitsNotice name={name} view={view} />
      </>
    )
  }
  // How far it's got is on its picture, in one line, and an Edit's film on its own bar: here, only what's to be done about it.
  if (asset.standing === "making") {
    const stalled = view.run?.stalled
    if (!stalled) return null
    const since = took(Math.max(0, Date.now() - stalled.since_ms))
    return (
      <div className="status bad">
        Stalled {since} on {stalled.machine}
        {stalled.usd_micros_per_hour != null && ` · ${usdPerHour(stalled.usd_micros_per_hour)}`} <Act label="Cancel" onClick={() => store.cancelRender(asset.name)} />
      </div>
    )
  }
  // Its models fit on none of its machines' disks (cl-1175): how much room it lacks, and where to get a machine with room.
  if (view.ui.noRoom) {
    return (
      <div className="status mak">
        {view.ui.noRoom.line} <Act label="Machines" onClick={store.ports.askMachine} />
      </div>
    )
  }
  // Its machines have no GPU, and nothing measured says it runs without one (cl-1279): why, and where to rent one.
  if (view.ui.noGpu) {
    return (
      <div className="status mak">
        {view.ui.noGpu.line} <Act label="Machines" onClick={store.ports.askMachine} />
      </div>
    )
  }
  if (view.ui.queued || isRenderAsked(view)) return null
  // A failure is its toast; unavailable media is labelled by the media view.
  return null
}

/** The corner changes output shape smoothly around Focus's center within its tool's bounds, committing once on release. */
function Corner({ name, view, width }: { name: string; view: NodeRecord; width: number }) {
  const store = useCanvasStore()
  const focusResize = useFocusResize()
  const focusResizeRef = useRef(focusResize)
  focusResizeRef.current = focusResize
  const tools = useSignal(store.tools)
  const control = view.asset && reshapes(view) ? fieldsOf(view.asset, tools).find((held) => held.type === "shape") : undefined
  const validRatio = (ratio: unknown): ratio is string => typeof ratio === "string" && ratio.split(":").length === 2 && ratio.split(":").map(Number).every((value) => value > 0 && Number.isFinite(value))
  const ratios = (control?.ratios ?? []).filter(validRatio)
  const resizable = Boolean(control && ratios.length !== 1)
  const dynamic = Boolean(control?.auto) && ratios.length !== 1
  const fallback = control?.default
  const defaultShape = ratios.length === 1 ? ratios[0] : validRatio(fallback) ? fallback : ratios[0] ?? "1:1"
  const held = control ? store.valueOf(name, control.field) : undefined
  const override = validRatio(held) ? held : null
  const hasOverride = held !== undefined && held !== null && held !== ""
  const badge = Boolean(control && view.ui.hereWords && (view.asset?.kind === "image" || view.asset?.kind === "video"))
  type ActiveDrag = {
    pointerId: number
    target: HTMLDivElement
    stage: FocusResizeStage | null
    bounds: { minRatio: number; maxRatio: number }
    start: { x: number; y: number }
    grabOffset: { x: number; y: number }
    control: ToolField
    latest: { clientX: number; clientY: number } | null
    moved: boolean
    lastShape: string | null
    rafId: number | null
    onKeyDown: (event: KeyboardEvent) => void
  }
  const drag = useRef<ActiveDrag | null>(null)
  const [nearest, setNearest] = useState<string | null>(null)
  const said = nearest ?? override
  const label = said ? ratioWords(said) : dynamic ? shortAutoWords(view) : ratioWords(defaultShape)

  const beginDrag = (active: ActiveDrag): boolean => {
    if (active.stage) return true
    const stage = focusResizeRef.current?.start()
    if (!stage) return false
    const clampGrip = (value: number) => Math.max(-24, Math.min(24, value))
    active.stage = stage
    active.grabOffset = stage.wasZoomed
      ? { x: 0, y: 0 }
      : {
          x: clampGrip(stage.frameRect.right - active.start.x),
          y: clampGrip(stage.frameRect.bottom - active.start.y),
        }
    return true
  }

  const applyPoint = (active: ActiveDrag, point: { clientX: number; clientY: number }): string | null => {
    if (!active.stage) return null
    const next = computeCenterFitResize(active.stage, point, active.grabOffset, active.bounds)
    focusResizeRef.current?.move(next.width, next.height)
    const shape = shapeNear(active.control, next.ratio)
    if (shape !== active.lastShape) {
      active.lastShape = shape
      setNearest(shape)
    }
    return shape
  }

  const teardownDrag = (active: ActiveDrag) => {
    if (active.rafId !== null) {
      cancelAnimationFrame(active.rafId)
      active.rafId = null
    }
    window.removeEventListener("keydown", active.onKeyDown, true)
    drag.current = null
    if (active.target.hasPointerCapture(active.pointerId)) {
      try {
        active.target.releasePointerCapture(active.pointerId)
      } catch {
        // Capture may already have been released by the browser.
      }
    }
  }

  const cancelDrag = () => {
    const active = drag.current
    if (!active) return
    const wasStarted = active.stage !== null
    teardownDrag(active)
    setNearest(null)
    if (wasStarted) focusResizeRef.current?.end(false)
  }

  useEffect(() => {
    if (!resizable) cancelDrag()
  }, [resizable])

  useEffect(() => () => {
    const active = drag.current
    if (!active) return
    const wasStarted = active.stage !== null
    if (active.rafId !== null) cancelAnimationFrame(active.rafId)
    window.removeEventListener("keydown", active.onKeyDown, true)
    drag.current = null
    if (wasStarted) focusResizeRef.current?.end(false)
  }, [])

  const moved = (event: PointerEvent<HTMLDivElement>) => {
    const active = drag.current
    if (!active || active.pointerId !== event.pointerId) return
    if (!active.moved) {
      if (Math.hypot(event.clientX - active.start.x, event.clientY - active.start.y) < 2) return
      if (!beginDrag(active)) {
        teardownDrag(active)
        setNearest(null)
        return
      }
      active.moved = true
    }
    active.latest = { clientX: event.clientX, clientY: event.clientY }
    if (active.rafId === null) {
      active.rafId = requestAnimationFrame(() => {
        active.rafId = null
        if (drag.current !== active || !active.latest) return
        applyPoint(active, active.latest)
      })
    }
  }

  const commit = (event: PointerEvent<HTMLDivElement>) => {
    const active = drag.current
    if (!active || active.pointerId !== event.pointerId) return
    const dragged = active.moved || Math.hypot(event.clientX - active.start.x, event.clientY - active.start.y) >= 2
    const finalShape = dragged && beginDrag(active) ? applyPoint(active, { clientX: event.clientX, clientY: event.clientY }) : null
    const wasStarted = active.stage !== null
    teardownDrag(active)
    if (finalShape) store.setShape(name, active.control, undefined, finalShape)
    if (wasStarted) focusResizeRef.current?.end(Boolean(finalShape))
    setNearest(null)
  }

  const abort = (event: PointerEvent<HTMLDivElement>) => {
    if (drag.current?.pointerId === event.pointerId) cancelDrag()
  }

  const resetShape = () => {
    if (!control) return
    cancelDrag()
    store.patchUi(name, { shape: undefined })
    if (dynamic) store.unshape(name, control.field)
    else void store.setField(name, control.field, defaultShape)
  }
  return (
    <>
      {badge && <span className="ratio-rest" data-output-aspect={label} title={said ? `Output aspect ratio: ${label}` : dynamic && view.ui.autoFrom ? `Output aspect ratio: ${autoWords(view)}` : "Output aspect ratio"}>
        {label}
        {hasOverride && <button type="button" className="ratio-clear canvas-control" aria-label={dynamic ? "Auto aspect ratio" : `Reset aspect ratio to ${defaultShape}`} title={dynamic ? "Back to Auto" : `Reset to ${defaultShape}`} onPointerDown={(event) => event.stopPropagation()} onClick={(event) => { event.stopPropagation(); resetShape() }}><Icon name="close" /></button>}
      </span>}
      {nearest && !badge && (
        <div className="ratio-live">
          <span>{ratioWords(nearest)}</span>
        </div>
      )}
      {resizable && (
        <div
          className="corner canvas-control"
          role="slider"
          aria-label="Its size"
          aria-valuenow={Math.round(width)}
          title="Drag to resize aspect ratio"
          tabIndex={-1}
          onClick={(event) => event.stopPropagation()}
          onPointerDown={(event) => {
            if (event.button !== 0 || !control || !resizable || !focusResize) return
            event.stopPropagation()
            event.preventDefault()
            if (drag.current) cancelDrag()
            const target = event.currentTarget
            try {
              target.setPointerCapture(event.pointerId)
            } catch {
              return
            }
            const onKeyDown = (keyEvent: KeyboardEvent) => {
              if (keyEvent.key !== "Escape") return
              keyEvent.preventDefault()
              keyEvent.stopPropagation()
              cancelDrag()
            }
            window.addEventListener("keydown", onKeyDown, true)
            drag.current = {
              pointerId: event.pointerId,
              target,
              stage: null,
              bounds: ratioBoundsOf(control),
              start: { x: event.clientX, y: event.clientY },
              grabOffset: { x: 0, y: 0 },
              control,
              latest: null,
              moved: false,
              lastShape: null,
              rafId: null,
              onKeyDown,
            }
          }}
          onPointerMove={moved}
          onPointerUp={commit}
          onPointerCancel={abort}
          onLostPointerCapture={abort}
        />
      )}
    </>
  )
}

/** Auto, as what it makes: `Auto · 9:16 from first frame` (se-128) for tooltip, and compact `Auto · 9:16` for display. */
const autoWords = (view: NodeRecord) => (view.ui.auto ? `Auto · ${ratioWords(view.ui.auto)}${view.ui.autoFrom ? ` from ${view.ui.autoFrom}` : ""}` : "Auto")
const shortAutoWords = (view: NodeRecord) => (view.ui.auto ? `Auto · ${ratioWords(view.ui.auto)}` : "Auto")
const compactAutoWords = (view: NodeRecord) => (view.ui.auto ? `Auto · ${ratioWords(view.ui.auto)}${view.ui.autoFrom ? ` · ${compactAutoFrom(view.ui.autoFrom)}` : ""}` : "Auto")

/** What a shape field makes with none set, past Auto: its default, else its first ratio, else 1:1. */
function shapeFallback(field: ToolField): string {
  const fixedRatio = field.ratios?.find((ratio): ratio is string => typeof ratio === "string" && ratioOf(ratio) !== undefined)
  return typeof field.default === "string" && ratioOf(field.default) ? field.default : fixedRatio ?? "1:1"
}

/** The shape a box makes, by its corner: the one set, else Auto. Open, the one set has an × that takes it back to Auto. Being pulled, the middle says it. */
function ShapeLine({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  const field = view.asset && fieldsOf(view.asset, tools).find((held) => held.type === "shape")
  if (!field || view.ui.shape) return null
  const held = store.valueOf(name, field.field)
  const fallback = shapeFallback(field)
  if (typeof held !== "string" || !ratioOf(held)) {
    const full = field.auto ? autoWords(view) : ratioWords(fallback)
    return <span className="ratio-rest" title={full}>{field.auto ? compactAutoWords(view) : ratioWords(fallback)}</span>
  }
  return (
    <span className="ratio-rest">
      {ratioWords(held)}
      {view.ui.here && (
        <button type="button" className="ratio-clear canvas-control" aria-label={field.auto ? "Auto shape" : `Reset aspect ratio to ${fallback}`} title={field.auto ? "Use automatic aspect ratio" : `Reset to ${fallback}`} onClick={() => field.auto ? store.unshape(name, field.field) : void store.setField(name, field.field, fallback)}>
          <Icon name="close" />
        </button>
      )}
    </span>
  )
}

/** Darkened background canvas shown exclusively in Edit mode (`<edit:target>`), with live Dual-Box preview when an `edit_frame` is saved. */
function EditTargetBackdrop({
  target,
  savedFrame,
}: {
  target: { targetName: string; sha256: string; width: number; height: number }
  savedFrame: CropRect | null
}) {
  const framed = Boolean(savedFrame && !isIdentityCrop(savedFrame))
  if (!framed || !savedFrame) {
    return (
      <div className="edit-target-backdrop" data-edit-backdrop={target.targetName} aria-hidden="true">
        <div className="edit-target-source">
          <Thumb sha256={target.sha256} cardWidth={HERE_THUMB} />
        </div>
      </div>
    )
  }

  const pct = (value: number) => `${value * 100}%`
  const box1InBox2 = {
    x: -savedFrame.x / savedFrame.w,
    y: -savedFrame.y / savedFrame.h,
    w: 1 / savedFrame.w,
    h: 1 / savedFrame.h,
  }
  const outpaintStrips = computeOutpaintStrips(savedFrame).map((strip) => ({
    x: (strip.x - savedFrame.x) / savedFrame.w,
    y: (strip.y - savedFrame.y) / savedFrame.h,
    w: strip.w / savedFrame.w,
    h: strip.h / savedFrame.h,
  }))
  const cropScrims = computeCropScrims(savedFrame).map((scrim) => ({
    x: (scrim.x - savedFrame.x) / savedFrame.w,
    y: (scrim.y - savedFrame.y) / savedFrame.h,
    w: scrim.w / savedFrame.w,
    h: scrim.h / savedFrame.h,
  }))

  return (
    <div
      className="edit-target-backdrop is-framed"
      data-edit-backdrop={target.targetName}
      data-edit-framed="true"
      aria-hidden="true"
    >
      <div className="edit-target-stage">
        {outpaintStrips.map((strip, index) => (
          <div
            key={`outpaint-${index}`}
            className="edit-target-outpaint-strip"
            style={{ left: pct(strip.x), top: pct(strip.y), width: pct(strip.w), height: pct(strip.h) }}
          />
        ))}
        <div
          className="edit-target-source is-framed"
          style={{ left: pct(box1InBox2.x), top: pct(box1InBox2.y), width: pct(box1InBox2.w), height: pct(box1InBox2.h) }}
        >
          <Thumb sha256={target.sha256} cardWidth={HERE_THUMB} />
        </div>
        {cropScrims.map((scrim, index) => (
          <div
            key={`scrim-${index}`}
            className="edit-target-crop-scrim"
            style={{ left: pct(scrim.x), top: pct(scrim.y), width: pct(scrim.w), height: pct(scrim.h) }}
          />
        ))}
      </div>
    </div>
  )
}

/** The box in Focus: its frame, its references beside it (left), its takes beside it (right), and under it its fields and Render, or what it says. */
const CardBody = memo(function CardBody({ name, width, actionsSlot }: { name: string; width: number; actionsSlot?: HTMLDivElement | null }) {
  const store = useCanvasStore()
  const view = useElement(name)
  const here = Boolean(view?.ui.here)
  const drawn = useSignal(store.drawn)
  const tools = useSignal(store.tools)
  useSignal(store.names)
  const [cropping, setCropping] = useState(false)
  // Its first text has taken the keys.
  useEffect(() => {
    if (store.focusing === name) store.focusing = null
  })
  // What it shows has been looked at: its dot goes (cl-928).
  const shownNow = view ? shownOf(view) : null
  const failedTake = here && view && !placingOf(view) && !view.asset?.timeline ? viewedFailedVersion(view) : null
  const showing = shownNow?.number
  const shownSha = shownNow?.sha256
  const unseen = view?.asset?.unseen
  const placing = view ? placingOf(view) : undefined
  const editTargetImg =
    here && view && !placing && !view.asset?.timeline && view.asset?.kind === "image" && Boolean(view.ui.hereWords)
      ? store.editTargetImage(name)
      : null
  const canCropOwn = Boolean(
    here &&
    view &&
    !placing &&
    !view.asset?.timeline &&
    !failedTake &&
    view.asset?.kind === "image" &&
    !view.ui.hereWords &&
    shownNow &&
    !shownNow.absent &&
    shownNow.field === "image" &&
    shownNow.width &&
    shownNow.height,
  )
  const canCropNow = canCropOwn || Boolean(editTargetImg)
  const inspectedVersion =
    here && view && !cropping && !placing && !view.ui.hereWords && !view.asset?.timeline
      ? (failedTake?.number ?? shownNow?.number)
      : undefined
  const inspectedTakeEligible = canHaveTakeDetails(view?.asset, inspectedVersion)
  const inspectedTake = useNodeTake(
    store.projectId,
    store.servedName(name),
    inspectedVersion,
    inspectedTakeEligible,
  )
  useEffect(() => {
    if (showing !== undefined && unseen?.includes(showing)) store.markSeen(name, showing)
  }, [store, name, showing, unseen])
  useEffect(() => {
    if (!canCropNow) setCropping(false)
  }, [canCropNow])
  useEffect(() => {
    setCropping(false)
  }, [name, showing, shownSha])
  if (!view) return null

  const asset = view.asset
  const shown = shownNow
  const canCrop = canCropNow
  const canOutpaint = Boolean(asset?.tool)
  const savedEditFrame = parseEditFrame(store.valueOf(name, "edit_frame"))
  const applyEditFrame = (frame: CropRect, srcW: number, srcH: number, targetVersion?: number) => {
    const nextFields = buildApplyEditFramePatch({
      name,
      view,
      tools,
      frame,
      srcW,
      srcH,
      targetVersion,
      currentValues: valuesOf(view),
    })
    const primary = asset ? mainText(fieldsOf(asset, tools)) : undefined
    if ("enhanced" in nextFields || (primary && primary.field in nextFields)) {
      rewriteStore.abortDraft(store.projectId, store.idOf(name) ?? name, store.activeDraftIdOf(name))
    }
    void store.setFields(name, nextFields)
    if (!view.ui.hereWords && asset?.tool) {
      store.openDraft(name)
    }
    say(
      isOutpaintRect(frame)
        ? "Outpaint frame saved — click Render to generate"
        : "Crop frame saved — click Render to generate",
    )
  }
  const clearEditFrame = () => {
    void store.setField(name, "edit_frame", null)
  }
  const toggleCrop = () => {
    if (!canCrop) return
    if (!cropping) store.ports.focusFit?.()
    setCropping((was) => !was)
  }
  const framingEditTarget = Boolean(cropping && editTargetImg)
  const frameAspect = framingEditTarget && editTargetImg
    ? editTargetImg.width / editTargetImg.height
    : here && view.ui.hereWords && editTargetImg && savedEditFrame && !isIdentityCrop(savedEditFrame)
      ? framePixelAspect(savedEditFrame, editTargetImg.width, editTargetImg.height)
      : aspectOf(view)
  const framePixels =
    framingEditTarget && editTargetImg
      ? { width: editTargetImg.width, height: editTargetImg.height }
      : (shown?.field === "image" || shown?.field === "video") && shown.width && shown.height
        ? { width: shown.width, height: shown.height }
        : undefined
  const face = faceOf(view)
  const canFlip = asset?.kind !== "image" && makes(view)
  const isWatching = Boolean(watched(view))
  // Belt-and-suspenders guard (Owner decision 2026-12-18): while watching a rendering/queued take,
  // prompts and draft parameter controls are NEVER editable.
  const editing =
    here &&
    !isWatching &&
    (asset?.kind === "image" || (asset?.kind === "video" && !asset.timeline) || canDraftNewTake(asset)
      ? Boolean(view.ui.hereWords)
      : asset?.timeline
        ? face === "edit"
        : Boolean(asset?.tool) || Boolean(view.ui.hereWords))
  const looking = here && asset?.kind !== "image" && !view.ui.hereWords && paints(view, tools)
  // An Edit is a video editor: its cut playing in the frame, its timeline under it, its versions beside it (cl-957).
  const cut = Boolean(asset?.timeline)
  // Under it: its fields and Render, or what it says (Status). Hidden while cropping.
  // Asset descriptions are intentionally omitted from the UI for now (Owner decision 2026-12-18).
  const under = here && !cropping && Boolean(asset) && !cut && !failedTake && (asset?.kind !== "image" || editing) && !(asset?.kind === "video" && !asset.timeline && !editing)
  // Any other video plays on the same transport and track, its segments on it (cl-965).
  const plays = asset?.kind === "video" && !asset.timeline && !editing && !failedTake && !isWatching
  // Its fields show under it, Render first (cl-938).
  const fielded = here && !cropping && !isWatching && Boolean(asset?.tool) && (canDraftNewTake(asset) ? editing : (asset?.kind !== "image" || editing) && !(asset?.kind === "video" && !asset.timeline && !editing)) && !looking
  // An approved box says nothing but what's asked of it: what's wrong with its words is on its controls.
  // Looking at a take, nothing of its tool: its warnings and state are the next take's too.
  const warned = view.ui.warnings?.length && !(asset?.pinned && canFlip && face === "media") && !looking
  const { drafts: cardDrafts, activeDraftId } = useDraftTakes(name)
  const hasTakes = shouldShowTakesRail(view, cardDrafts.length)
  const takeRefsOverride =
    !view.ui.hereWords && !cut && inspectedVersion !== undefined
      ? !inspectedTakeEligible
        ? { origin: "imported" as const }
        : inspectedTake.isLoading || !inspectedTake.data
          ? { pending: true }
          : {
              origin: inspectedTake.data.origin,
              tool: inspectedTake.data.routed?.tool ?? inspectedTake.data.tool,
              fields: inspectedTake.data.fields ?? null,
              includeEditTargets: true,
            }
      : undefined
  const focusRefs = here && asset && !placing && !cut ? collectFocusReferences(store, name, view, tools, takeRefsOverride) : []
  const hasRefs = focusRefs.length > 0
  const savedFrameDims =
    savedEditFrame && !isIdentityCrop(savedEditFrame)
      ? editTargetImg
        ? computeFramePixels(savedEditFrame, editTargetImg.width, editTargetImg.height)
        : shown?.width && shown?.height
          ? computeFramePixels(savedEditFrame, shown.width, shown.height)
          : null
      : null
  const footerRoom = cut || cropping ? 0 : fielded ? ((asset?.kind === "image" || asset?.kind === "video") && !asset.timeline ? 320 : 220) : view.ui.slowOpen ? 160 : 0
  const style: CSSProperties & Record<`--${string}`, string | number> = { width: "100%", "--focus-footer-room": `${footerRoom}px` }
  return (
    <div
      className={`card focus-card ${hasRefs ? "has-refs" : ""} ${!hasTakes ? "has-no-takes" : ""} ${view.ui.here && !view.ui.hereWords && view.asset?.pinned && !shownOf(view)?.absent && shownOf(view)?.number === view.asset.approved ? "showing-approved" : ""} ${here ? "here" : ""} ${view.ui.hot ? "hot" : ""} ${cut ? "edits" : ""} ${plays ? "plays" : ""}`}
      data-asset={view.localName}
      data-kind={kindOf(view)}
      data-attached={view.ui.attachedTo ? "true" : undefined}
      style={style}
      onClick={buttonsOnly}
    >
      <FocusReferences refs={focusRefs} />
      {!placing && !cut && <FocusActions view={view} name={name} canCrop={canCrop} cropping={cropping} editMode={Boolean(editTargetImg)} onToggleCrop={toggleCrop} actionsSlot={actionsSlot} />}
      {cut ? <VideoEditor name={name} settings={here && asset?.tool && <AssetEdit name={name} view={view} editing />} /> : <FocusFrame aspect={frameAspect} pixels={failedTake ? undefined : framePixels} fitted={!failedTake && asset?.kind !== "text"} zooms={!failedTake} full={plays} cropping={cropping} under={plays ? <VideoTransport name={name} view={view} /> : undefined}>
        {failedTake && asset ? (
          <FailedTakePanel
            name={name}
            asset={asset}
            version={failedTake}
            onEditDraft={canDraftNewTake(asset) ? () => store.openDraft(name) : undefined}
          />
        ) : framingEditTarget && editTargetImg ? (
          <>
            <div className="crop-edit-preview">
              <Thumb sha256={editTargetImg.sha256} cardWidth={HERE_THUMB} />
            </div>
            <CropOverlay
              name={name}
              version={editTargetImg.version}
              srcW={editTargetImg.width}
              srcH={editTargetImg.height}
              canOutpaint={canOutpaint}
              defaultOutpaint
              canInstantCrop={editTargetImg.targetName === name}
              initialRect={savedEditFrame}
              onApplyFrame={(frame) =>
                applyEditFrame(
                  frame,
                  editTargetImg.width,
                  editTargetImg.height,
                  editTargetImg.targetName === name ? editTargetImg.version : undefined,
                )
              }
              onClearFrame={clearEditFrame}
              onClose={() => setCropping(false)}
            />
          </>
        ) : (
          <>
            <Media view={view} name={name} cardWidth={here ? HERE_THUMB : bodyWidth(view, width)} restWidth={width}>
              {here && editing && editTargetImg && (
                <EditTargetBackdrop target={editTargetImg} savedFrame={savedEditFrame} />
              )}
              {here && (asset?.kind === "text" && !asset.tool ? <TextAsset name={name} view={view} /> : !isWatching ? <InFrame key={activeDraftId ?? "live"} name={name} view={view} /> : null)}
              {here && editing && view.ui.continuing && <LeadIn name={name} view={view} />}
              {drawn && asset && !placing && editing && <Corner name={name} view={view} width={width} />}
              {here && editing && !cropping && savedEditFrame && !isIdentityCrop(savedEditFrame) && (
                <div className="focus-edit-frame-pill canvas-control" data-edit-frame-active="true">
                  <span>
                    {isOutpaintRect(savedEditFrame) ? "Outpaint frame" : "Crop frame"}
                    {savedFrameDims ? ` · ${savedFrameDims.pxW}×${savedFrameDims.pxH}` : ""}
                  </span>
                  {canCrop && (
                    <button type="button" onClick={toggleCrop}>
                      Adjust
                    </button>
                  )}
                  <button type="button" aria-label="Clear saved frame" onClick={clearEditFrame}>
                    Clear
                  </button>
                </div>
              )}
            </Media>
            {cropping && canCrop && shown?.width && shown?.height && (
              <CropOverlay
                name={name}
                version={shown.number}
                srcW={shown.width}
                srcH={shown.height}
                canOutpaint={canOutpaint}
                canInstantCrop
                initialRect={savedEditFrame}
                onApplyFrame={(frame) => applyEditFrame(frame, shown.width!, shown.height!, shown.number)}
                onClearFrame={clearEditFrame}
                onClose={() => setCropping(false)}
              />
            )}
          </>
        )}
      </FocusFrame>}
      {plays && <Segments name={name} view={view} />}
      {here && !cropping && asset?.tool && !placing && (Boolean(view.ui.hereWords) || cut) && <ToolLine name={name} view={view} width={width} />}
      {here && !cropping && !placing && !view.ui.hereWords && !cut && (
        <TakeDetails name={name} view={view} versionNumber={failedTake?.number ?? shown?.number} />
      )}
      {here && !cropping && asset && asset.kind !== "image" && !view.ui.hereWords && !placing && !looking && <ShapeLine name={name} view={view} />}
      {view.ui.refused && <div className="refused-line">{view.ui.refused}</div>}
      {here && asset && (asset.kind !== "text" || asset.tool) && (!asset.timeline || cut) && <Takes view={view} name={name} width={width} />}
      {/* Slow here, opened from Render's row where nothing else is under the box (cl-1004). */}
      {here && !cropping && asset && !under && view.ui.slowOpen && (
        <div className="here-under canvas-control">
          <div className="here-all">
            <SlowNotice name={name} view={view} />
          </div>
        </div>
      )}
      {under && asset && (
        <div className="here-under canvas-control">
          <div className="here-all">
            {(asset.kind !== "text" || asset.tool) && <>
              {/* Slow here, opened from Render's row: first under the frame (cl-1004). */}
              <SlowNotice name={name} view={view} />
              {editing && asset.kind === "video" && !asset.timeline && <ContinueFrom name={name} view={view} />}
              {asset.kind !== "image" && !editing && <Bar view={view} name={name} />}
              {/* Looking at a take an image tool made, hide its tool and words: they belong to the next take. */}
              {/* With no tool, a picture or a video asks nothing and has nothing to render (Paul, 11-12). */}
              {!isWatching && !looking && (canDraftNewTake(asset) ? editing : asset.kind !== "image" || editing) && Boolean(asset.tool) && <AssetEdit name={name} view={view} editing={editing} />}
              {asset.kind !== "image" && !view.ui.hereWords && <TakeName view={view} />}
              {view.ui.warned && warned ? (
                <div className="warned-lines">
                  {view.ui.warnings!.map((warning) => (
                    <p key={warning}>{noHash(warning)}</p>
                  ))}
                </div>
              ) : null}
              {!looking && <Status view={view} name={name} />}
            </>}
          </div>
        </div>
      )}
    </div>
  )
})

export function FocusedCard({ name, actionsSlot }: { name: string; actionsSlot?: HTMLDivElement | null }) {
  const store = useCanvasStore()
  const view = useElement(name)
  if (!view) return null
  return <CardBody key={store.idOf(name) ?? name} name={name} width={store.poseOf(name)?.w ?? widthFor(view)} actionsSlot={actionsSlot} />
}

import { type CSSProperties, type MouseEvent, type ReactNode, memo, useEffect, useState } from "react"
import { useRewriterSetting } from "../panels/common"
import { useSignal } from "../ui/signal"
import { AssetEdit, InFrame, TextAsset } from "./AssetEdit"
import type { GoesOnFrom } from "./CanvasStore"
import { CornerResize } from "./card/CornerResize"
import { EditTargetBackdrop } from "./card/EditTargetBackdrop"
import { FocusActions } from "./card/FocusActions"
import { FocusControlsRow, FocusFooter, hasStatusNotice, Status } from "./card/FocusFooter"
import { TakesRail } from "./card/TakesRail"
import {
  canCropOwnImage,
  canResolveEditTarget,
  type CardSurfaceMode,
  type CardViewModel,
  deriveCardViewModel,
  HERE_THUMB,
  resolveInspectedVersion,
  type SavedFramePill,
  type EditTargetImage,
} from "./cardViewModel"
import { ChatCard } from "./ChatCard"
import { useCanvasStore, useDraftTakes, useElement } from "./context"
import { CharacterFocus } from "./character/CharacterFocus"
import { SceneFocus } from "./scene/SceneFocus"
import type { CropRect } from "./cropMath"
import { CropOverlay } from "./CropOverlay"
import { FailedTakePanel } from "./FailedTakePanel"
import { FocusFrame } from "./FocusFrame"
import { SeamPicture } from "./FocusLine"
import { FocusColumn, useChatBeside } from "./FocusColumn"
import { FocusReferences } from "./FocusReferences"
import { FocusSettings } from "./FocusSettings"
import { Media, Thumb } from "./Media"
import { buildApplyEditFramePatch, collectFocusReferences } from "./referenceColumn"
import { SlowNotice } from "./RenderTime"
import { VideoTransport } from "./Segments"
import { bodyWidth, shownOf, valueIn, valuesOf, widthFor } from "./shown"
import type { NodeRecord } from "./state"
import { useNodeTake } from "./TakeDetails"
import { TakeSigns } from "./TakeSigns"
import { canHaveTakeDetails } from "./takeDetailsData"
import { VideoDirectorChat } from "./timeline/VideoDirectorChat"
import { onTimeline } from "./timeline/opens"
import { VideoEditor } from "./timeline/VideoEditor"
import { videoView, VideoTimeline } from "./timeline/VideoTimeline"

/** A button on a card does its one thing, and a field takes the click: neither selects it. Only those: a click on the card's panels
 *  (its fields, its takes) goes on up, as a drawer open beside it closes on a click that began outside it (Paul's click-off rule). */
export function buttonsOnly(event: MouseEvent) {
  if ((event.target as Element).closest("button, input, textarea, select, .mention-text")) event.stopPropagation()
}

interface CardSurfaceRenderContext {
  readonly view: NodeRecord
  readonly name: string
  readonly width: number
  readonly vm: CardViewModel
  readonly renderInFrame: () => ReactNode
  readonly openDraft: () => void
  readonly toggleCrop: () => void
  readonly closeCrop: () => void
  readonly applyEditFrame: (frame: CropRect, srcW: number, srcH: number, targetVersion?: number) => void
  readonly clearEditFrame: () => void
  /** At the title's right end. */
  readonly actionsSlot?: HTMLElement | null
  readonly edited?: EditTargetImage | null
  /** What it goes on from. */
  readonly from?: GoesOnFrom
  /** The panel below the frame (cl-1927). */
  readonly below?: ReactNode
}

type CardSurfaceRendererMap = {
  readonly [K in CardSurfaceMode["kind"]]: (
    mode: Extract<CardSurfaceMode, { kind: K }>,
    ctx: CardSurfaceRenderContext,
  ) => ReactNode
}

/**
 * Shared media-in-frame renderer preserving React tree identity across every media-backed mode:
 * `<FocusFrame>` always owns the exact same `Fragment -> [<Media>, cropOverlay]` structure, and `<Media>`
 * always keeps its 4 child slots in fixed positions so switching view/edit/crop never remounts `<Media>` or `<InFrame>`.
 */
function renderMediaInFrame(
  ctx: CardSurfaceRenderContext,
  options: {
    readonly fitted?: boolean
    readonly full?: boolean
    readonly cropping?: boolean
    readonly under?: ReactNode
    readonly backdrop?: ReactNode
    readonly showCorner?: boolean
    readonly savedFramePill?: SavedFramePill | null
    readonly cropOverlay?: ReactNode
  } = {},
): ReactNode {
  const { view, name, width, vm, renderInFrame, toggleCrop, clearEditFrame } = ctx
  const pill = options.savedFramePill ?? null
  const file = shownOf(view)
  return (
    <FocusFrame
      aspect={vm.frameAspect}
      pixels={vm.framePixels}
      fitted={options.fitted ?? true}
      zooms={Boolean(file && !file.absent && (file.field === "image" || file.field === "video")) || Boolean(vm.editing && view.asset?.tool)}
      full={options.full ?? false}
      cropping={options.cropping ?? false}
      under={options.under}
      below={ctx.below}
      sheet={ctx.vm.editing}
    >
      <>
        <Media view={view} name={name} cardWidth={vm.here ? HERE_THUMB : bodyWidth(view, width)} restWidth={width}>
          {options.backdrop ?? null}
          {renderInFrame()}
          {vm.framed && !vm.isCropping && !vm.isEditingWords && <TakeSigns name={name} view={view} crop={vm.canCrop && !vm.saving ? toggleCrop : undefined} />}
          {options.showCorner ? <CornerResize name={name} view={view} width={width} /> : null}
          {pill ? (
            <div className="focus-edit-frame-pill canvas-control" data-edit-frame-active="true">
              <span>
                {pill.label}
                {pill.dimensions ? ` · ${pill.dimensions}` : ""}
              </span>
              {pill.canAdjust && (
                <button type="button" onClick={toggleCrop}>
                  Adjust
                </button>
              )}
              <button type="button" aria-label="Clear saved frame" onClick={clearEditFrame}>
                Clear
              </button>
            </div>
          ) : null}
        </Media>
        {options.cropOverlay ?? null}
      </>
    </FocusFrame>
  )
}

/** Exhaustive typed surface dispatch table matching every `CardSurfaceMode` variant. */
const NODE_RENDERERS: CardSurfaceRendererMap = {
  video_editor: (mode, ctx) => (
    <VideoEditor
      name={ctx.name}
      settings={mode.showSettings && <AssetEdit name={ctx.name} view={ctx.view} editing />}
      actions={ctx.actionsSlot}
    />
  ),
  failed_take: (mode, ctx) => (
    <FocusFrame aspect={ctx.vm.frameAspect} pixels={undefined} fitted={false} zooms={false} full={false} cropping={false} below={ctx.below}>
      <FailedTakePanel
        name={ctx.name}
        asset={mode.asset}
        version={mode.version}
        onEditDraft={mode.canEditDraft ? ctx.openDraft : undefined}
        editLabel={onTimeline(ctx.view) ? "Timeline" : undefined}
      />
    </FocusFrame>
  ),
  crop_edit_target: (mode, ctx) => (
    <FocusFrame aspect={ctx.vm.frameAspect} pixels={ctx.vm.framePixels} fitted zooms full={false} cropping>
      <>
        <div className="crop-edit-preview">
          <Thumb sha256={mode.target.sha256} cardWidth={HERE_THUMB} />
        </div>
        <CropOverlay
          name={ctx.name}
          version={mode.target.version}
          srcW={mode.target.width}
          srcH={mode.target.height}
          canOutpaint={mode.canOutpaint}
          defaultOutpaint
          defaultPreserveInterior={false}
          canInstantCrop={mode.canInstantCrop}
          initialRect={mode.initialRect}
          onApplyFrame={(frame) =>
            ctx.applyEditFrame(
              frame,
              mode.target.width,
              mode.target.height,
              mode.canInstantCrop ? mode.target.version : undefined,
            )
          }
          onClearFrame={ctx.clearEditFrame}
          onClose={ctx.closeCrop}
        />
      </>
    </FocusFrame>
  ),
  crop_own_image: (mode, ctx) =>
    renderMediaInFrame(ctx, {
      cropping: true,
      cropOverlay: (
        <CropOverlay
          name={ctx.name}
          version={mode.shown.number}
          srcW={mode.shown.width}
          srcH={mode.shown.height}
          canOutpaint={mode.canOutpaint}
          defaultPreserveInterior={true}
          canInstantCrop
          initialRect={mode.initialRect}
          onApplyFrame={(frame) => ctx.applyEditFrame(frame, mode.shown.width, mode.shown.height, mode.shown.number)}
          onClearFrame={ctx.clearEditFrame}
          onClose={ctx.closeCrop}
        />
      ),
    }),
  image_editing: (mode, ctx) =>
    renderMediaInFrame(ctx, {
      backdrop: mode.editTarget ? (
        <EditTargetBackdrop target={mode.editTarget} savedFrame={ctx.vm.savedEditFrame} />
      ) : null,
      showCorner: ctx.vm.showCorner,
      savedFramePill: ctx.vm.savedFramePill,
    }),
  image_viewing: (_mode, ctx) => renderMediaInFrame(ctx),
  video_editing: (_mode, ctx) =>
    renderMediaInFrame(ctx, {
      backdrop: ctx.edited ? <EditTargetBackdrop target={ctx.edited} savedFrame={null} /> : ctx.from ? <SeamPicture from={ctx.from} /> : null,
      showCorner: ctx.vm.showCorner,
      savedFramePill: ctx.vm.savedFramePill,
    }),
  video_director_chat: (_mode, ctx) => (
    <VideoDirectorChat
      name={ctx.name}
      view={ctx.view}
      status={<Status view={ctx.view} name={ctx.name} />}
    />
  ),
  video_timeline: (mode, ctx) =>
    renderMediaInFrame(ctx, {
      full: true,
      under: !mode.isWatching && ctx.vm.plays ? <VideoTransport name={ctx.name} view={ctx.view} /> : undefined,
    }),
  video_playing: (mode, ctx) =>
    renderMediaInFrame(ctx, {
      full: mode.plays,
      under: mode.plays ? <VideoTransport name={ctx.name} view={ctx.view} /> : undefined,
    }),
  text_note: (_mode, ctx) =>
    renderMediaInFrame(ctx, {
      fitted: false,
      showCorner: ctx.vm.showCorner,
      savedFramePill: ctx.vm.savedFramePill,
    }),
  text_tool: (_mode, ctx) =>
    renderMediaInFrame(ctx, {
      fitted: false,
      showCorner: ctx.vm.showCorner,
      savedFramePill: ctx.vm.savedFramePill,
    }),
  media_card: (_mode, ctx) =>
    renderMediaInFrame(ctx, {
      showCorner: ctx.vm.showCorner,
      savedFramePill: ctx.vm.savedFramePill,
    }),
}

function renderCardSurface(mode: CardSurfaceMode, ctx: CardSurfaceRenderContext): ReactNode {
  const renderer = NODE_RENDERERS[mode.kind] as (
    surface: CardSurfaceMode,
    context: CardSurfaceRenderContext,
  ) => ReactNode
  return renderer(mode, ctx)
}

/** The box in Focus: its frame, its references beside it (left), its takes beside it (right), and under it its fields and Render, or what it says. */
const CardBody = memo(function CardBody({
  name,
  width,
  actionsSlot,
}: {
  name: string
  width: number
  actionsSlot?: HTMLDivElement | null
}) {
  const store = useCanvasStore()
  const view = useElement(name)
  const beside = useChatBeside()
  const drawn = useSignal(store.drawn)
  const tools = useSignal(store.tools)
  useSignal(store.names)
  const [cropping, setCropping] = useState(false)
  const [sourcePreviewFor, setSourcePreviewFor] = useState<string | null>(null)
  const { drafts: cardDrafts, activeDraftId } = useDraftTakes(name)
  const rewriterSetting = useRewriterSetting()

  // Its first text has taken the keys.
  useEffect(() => {
    if (store.focusing === name) store.focusing = null
  })

  // What it shows has been looked at: its dot goes (cl-928).
  const shownNow = view ? shownOf(view) : null
  const showing = shownNow?.number
  const shownSha = shownNow?.sha256
  const unseen = view?.asset?.unseen
  const editTargetImg = view && canResolveEditTarget(view) ? store.editTargetImage(name) : null
  const canCropNow = Boolean(view && (canCropOwnImage(view) || editTargetImg))
  const inspectedVersion = resolveInspectedVersion(view, cropping, store.files)
  const inspectedTakeEligible = canHaveTakeDetails(view?.asset, inspectedVersion)
  const inspectedTake = useNodeTake(
    store.projectId,
    store.servedName(name),
    inspectedVersion,
    inspectedTakeEligible,
  )

  const timelineKey = `${name}:${showing ?? ""}:${shownSha ?? ""}:${view?.ui.focusTab ?? "video"}`

  useEffect(() => {
    if (showing !== undefined && unseen?.includes(showing)) store.markSeen(name, showing)
  }, [store, name, showing, unseen])
  useEffect(() => {
    if (!canCropNow) setCropping(false)
  }, [canCropNow])
  useEffect(() => {
    setCropping(false)
  }, [name, showing, shownSha])
  useEffect(() => {
    setSourcePreviewFor(null)
  }, [timelineKey])

  if (!view) return null

  const takeRefsOverride =
    inspectedVersion !== undefined
      ? !inspectedTakeEligible
        ? { origin: "imported" as const }
        : inspectedTake.isLoading || !inspectedTake.data
          ? { pending: true }
          : {
              origin: inspectedTake.data.origin,
              tool: inspectedTake.data.routed?.tool ?? inspectedTake.data.tool,
              fields: inspectedTake.data.fields ?? null,
              omittedReferences: inspectedTake.data.omitted_references ?? null,
            }
      : undefined
  const focusRefs =
    view.ui.here && view.asset && !view.asset.timeline
      ? collectFocusReferences(store, name, view, tools, takeRefsOverride, rewriterSetting)
      : []

  const vm = deriveCardViewModel({
    view,
    name,
    tools,
    drawn,
    cropping,
    editTargetImg,
    pictureInFrame: store.pictureInFrame(name),
    hasRefs: focusRefs.length > 0,
  })

  const inspectSource = sourcePreviewFor === timelineKey
  const setInspectSource = (open: boolean) => setSourcePreviewFor(open ? timelineKey : null)
  const timeline = vm.surface.kind === "video_timeline" ? videoView(view, vm.plays, inspectSource) : undefined
  const isDirectorChat = vm.surface.kind === "video_director_chat"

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
    void store.setFields(name, nextFields)
    if (!view.ui.hereWords && view.asset?.tool) {
      store.openDraft(name)
    }
  }
  const clearEditFrame = () => {
    void store.setField(name, "edit_frame", null)
  }
  const toggleCrop = () => {
    if (!vm.canCrop || vm.saving) return
    if (!vm.isCropping) store.ports.focusFit?.()
    setCropping((was) => !was)
  }

  const surfaceCtx: CardSurfaceRenderContext = {
    view,
    name,
    width,
    vm,
    renderInFrame: () =>
      vm.inFrameMode === "text_asset" ? (
        <TextAsset name={name} view={view} />
      ) : vm.inFrameMode === "in_frame" ? (
        <InFrame key={cardDrafts.find((draft) => draft.id === activeDraftId)?.createdAt ?? "live"} name={name} view={view} />
      ) : null,
    openDraft: () => (onTimeline(view) ? store.patchUi(name, { viewed: undefined, focusTab: "video" }) : store.openDraft(name)),
    toggleCrop,
    closeCrop: () => setCropping(false),
    applyEditFrame,
    clearEditFrame,
    actionsSlot,
    edited: vm.surface.kind === "video_editing" && vm.framed ? store.editedVideo(name) : null,
    from: vm.surface.kind === "video_editing" && vm.framed ? store.goesOnFrom(name)?.film : undefined,
    below: vm.framed && !vm.isCropping ? <FocusSettings name={name} view={view} vm={vm} onToggleCrop={toggleCrop} /> : undefined,
  }

  const standaloneStatus = !vm.showUnder && !vm.isCropping && Boolean(view.asset) && hasStatusNotice(view, store.nameWillBe(name))
  const style: CSSProperties & Record<`--${string}`, string | number> = {
    width: "100%",
    "--focus-footer-room": `${vm.footerRoom || (standaloneStatus ? 220 : 0)}px`,
  }

  const chat = view.ui.here && view.asset ? store.chatOf(name) : undefined
  if (chat) {
    return (
      <div className="card focus-card chat-card here" data-asset={view.localName} data-kind={vm.kind} onClick={buttonsOnly}>
        <ChatCard name={name} view={view} field={chat} status={<Status view={view} name={name} />} />
      </div>
    )
  }

  return (
    <div
      className={`${vm.cardClassName}${!beside ? "" : vm.framed ? " has-refs has-chat" : vm.edits ? " has-chat" : ""}`}
      data-asset={view.localName}
      data-kind={vm.kind}
      style={style}
      onClick={buttonsOnly}
    >
      {vm.edits && beside && <FocusColumn />}
      {vm.framed && (beside || focusRefs.length > 0) ? <FocusColumn><FocusReferences refs={focusRefs} signs /></FocusColumn> : <FocusReferences refs={focusRefs} signs={vm.framed} />}
      {!timeline && !isDirectorChat && vm.showFocusActions && (
        <FocusActions
          view={view}
          name={name}
          canCrop={vm.canCrop && !vm.framed}
          saving={vm.saving}
          cropping={vm.isCropping}
          onToggleCrop={toggleCrop}
          actionsSlot={actionsSlot}
        />
      )}
      {isDirectorChat ? (
        renderCardSurface(vm.surface, surfaceCtx)
      ) : timeline ? (
        timeline.invalid ? (
          <>
            {renderCardSurface(vm.surface, surfaceCtx)}
            <VideoTimeline view={view} mode={timeline} onInspectSource={setInspectSource} />
          </>
        ) : (
          <VideoTimeline
            view={view}
            mode={timeline}
            onInspectSource={setInspectSource}
            frameAspect={vm.frameAspect}
            framePixels={vm.framePixels}
            directMedia={
              <Media
                view={view}
                name={name}
                cardWidth={vm.here ? HERE_THUMB : bodyWidth(view, width)}
                restWidth={width}
              />
            }
          />
        )
      ) : (
        <>
          {renderCardSurface(vm.surface, surfaceCtx)}
          {!vm.framed && <FocusControlsRow name={name} view={view} width={width} vm={vm} />}
        </>
      )}
      {vm.showTakesRail && <TakesRail view={view} name={name} width={width} />}
      {timeline || isDirectorChat ? (
        <div className="plan-status-area canvas-control">
          <SlowNotice name={name} view={view} />
          <Status view={view} name={name} />
        </div>
      ) : (
        !vm.framed && <FocusFooter name={name} view={view} vm={vm} />
      )}
    </div>
  )
})

export function FocusedCard({ name, actionsSlot }: { name: string; actionsSlot?: HTMLDivElement | null }) {
  const store = useCanvasStore()
  const view = useElement(name)
  if (!view) return null
  if (view.asset?.fields?.character != null) return <CharacterFocus key={view.id} name={name} view={view} />
  if (valueIn(view, "scene") != null) return <SceneFocus key={view.id} name={name} view={view} />
  return (
    <CardBody
      key={store.idOf(name) ?? name}
      name={name}
      width={store.poseOf(name)?.w ?? widthFor(view)}
      actionsSlot={actionsSlot}
    />
  )
}

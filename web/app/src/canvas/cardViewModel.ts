import type { Asset, ErrorBody, Tool, ToolField, VersionPrefix } from "../api/calcifer"
import {
  type CropRect,
  framePixelAspect,
  framePixels as computeFramePixels,
  isIdentityCrop,
  isOutpaintRect,
  parseEditFrame,
} from "./cropMath"
import { isEdit } from "./controls"
import { stripRolePrefix } from "./ranges"
import { ratioWords } from "./ratios"
import {
  aspectOf,
  faceOf,
  madeHere,
  paints,
  ratioOf,
  shownOf,
  valueIn,
  viewedFailedVersion,
  watched,
  type Shown,
} from "./shown"
import { onlyHere, type PageFiles } from "./pageFiles"
import type { NodeRecord } from "./state"
import { isVideoTimelineNode } from "./timeline/opens"
import { canDraftNewTake, projectNodeTakes } from "./takeOrder"

/** An empty box for a picture, a video or a sound whose model was taken off: it asks for one. */
export const wantsModel = (asset: Asset) => ["image", "video", "audio"].includes(asset.kind) && !asset.fields?.character && !asset.sha256 && !asset.prefixes?.some((version) => !version.failure)

/** How wide a picture is asked for while the canvas is drawn in on it. */
export const HERE_THUMB = 960

export type FailedVersion = VersionPrefix & { failure: ErrorBody }

export interface EditTargetImage {
  readonly targetName: string
  readonly version?: number
  readonly sha256: string
  readonly width: number
  readonly height: number
}

export interface SavedFramePill {
  readonly label: "Expanded · picture kept" | "Expanded" | "Cropped"
  readonly dimensions?: string
  readonly canAdjust: boolean
}

export type InFrameMode = "text_asset" | "in_frame" | "none"

/**
 * Mutually-exclusive primary surface modes for `CardBody`, in strict precedence order:
 * `video_editor` > `failed_take` > `crop_edit_target` > `crop_own_image`
 * > `image_editing` > `image_viewing` > `video_director_chat` > `video_timeline`
 * > `video_editing` > `video_playing` > `text_note` > `text_tool` > `media_card`.
 */
export type CardSurfaceMode =
  | { readonly kind: "video_editor"; readonly showSettings: boolean }
  | {
      readonly kind: "failed_take"
      readonly asset: Asset
      readonly version: FailedVersion
      readonly canEditDraft: boolean
    }
  | {
      readonly kind: "crop_edit_target"
      readonly target: EditTargetImage
      readonly canOutpaint: boolean
      readonly canInstantCrop: boolean
      readonly initialRect: CropRect | null
    }
  | {
      readonly kind: "crop_own_image"
      readonly shown: Shown & { readonly width: number; readonly height: number }
      readonly canOutpaint: boolean
      readonly initialRect: CropRect | null
    }
  | {
      readonly kind: "image_editing"
      readonly editTarget: EditTargetImage | null
    }
  | {
      readonly kind: "image_viewing"
      readonly isWatching: boolean
    }
  | { readonly kind: "video_editing" }
  | { readonly kind: "video_director_chat" }
  | {
      readonly kind: "video_timeline"
      readonly isWatching: boolean
    }
  | {
      readonly kind: "video_playing"
      readonly plays: boolean
      readonly isWatching: boolean
    }
  | { readonly kind: "text_note" }
  | {
      readonly kind: "text_tool"
      readonly editing: boolean
      readonly isWatching: boolean
    }
  | {
      readonly kind: "media_card"
      readonly editing: boolean
      readonly isWatching: boolean
    }

export interface CardViewModelInput {
  readonly view: NodeRecord
  readonly name?: string
  readonly tools: Map<string, Tool>
  readonly drawn: boolean
  readonly cropping: boolean
  readonly editTargetImg: EditTargetImage | null
  /** The picture that a tool without words asks for, while it's written (`pictureInFrame`). */
  readonly pictureInFrame?: { readonly width: number; readonly height: number } | null
  readonly hasRefs: boolean
}

/** Complete, pure view-model derived for `CardBody` without React or DOM dependencies. */
export interface CardViewModel {
  readonly surface: CardSurfaceMode
  readonly kind: string
  readonly here: boolean
  readonly cut: boolean
  readonly editing: boolean
  readonly isEditingWords: boolean
  readonly isWatching: boolean
  readonly plays: boolean
  readonly canCrop: boolean
  /** The picture shown is only on this page yet: it can be cropped once it's saved. */
  readonly saving: boolean
  readonly isCropping: boolean
  readonly fitted: boolean
  readonly frameAspect: number
  readonly framePixels?: { readonly width: number; readonly height: number }
  readonly savedEditFrame: CropRect | null
  readonly savedFramePill: SavedFramePill | null
  readonly inFrameMode: InFrameMode
  readonly showCorner: boolean
  readonly showFocusActions: boolean
  readonly showToolLine: boolean
  readonly showTakeDetails: boolean
  readonly inspectedVersion?: number
  readonly showShapeLine: boolean
  readonly showTakesRail: boolean
  readonly showStandaloneSlowNotice: boolean
  readonly showUnder: boolean
  readonly showUnderBody: boolean
  readonly showBar: boolean
  readonly showAssetEdit: boolean
  readonly showStatus: boolean
  readonly hasRefs: boolean
  readonly hasTakes: boolean
  readonly showApproved: boolean
  readonly footerRoom: number
  readonly cardClassName: string
  /** In the new frame of Focus (cl-1927): what it's set to stands in a panel below its picture. */
  readonly framed: boolean
  /** An Edit in Focus: its film, its timeline below it. */
  readonly edits: boolean
}

/** The boxes that have the new frame of Focus (cl-1927): every picture but a character's. */
export const isFramed = (asset: Asset | null | undefined): boolean => (asset?.kind === "image" && !asset.fields?.character) || (asset?.kind === "video" && !asset.timeline && asset.fields?.video_timeline == null)

/** Whether a part of a longer video on its way is finished, and can be watched. */
export const partsMade = (view: Pick<NodeRecord, "run">): boolean => Boolean(view.run?.video_progress?.completed_frames)

/** Data attribute `data-kind` classifying a focused card's role. */
export function kindOf(view: NodeRecord): string {
  const asset = view.asset
  if (!asset) return ""
  if (madeHere(asset.tool)) return asset.kind === "video" ? "edit" : "frame"
  if (asset.field && !asset.tool) return asset.kind
  return asset.kind === "video" ? "shot" : asset.kind
}

/** Whether `view` can look up an `<edit:target>` image for Dual-Box framing in Focus. */
export function canResolveEditTarget(view: NodeRecord): boolean {
  return Boolean(
    view.ui.here &&
      !view.asset?.timeline &&
      view.asset?.kind === "image" &&
      view.ui.hereWords,
  )
}

/** Whether `view` can enter crop/outpaint mode directly on its own displayed image take. */
export function canCropOwnImage(view: NodeRecord): boolean {
  if (
    !view.ui.here ||
    view.asset?.timeline ||
    viewedFailedVersion(view) ||
    view.asset?.kind !== "image" ||
    view.ui.hereWords
  ) {
    return false
  }
  const shown = shownOf(view)
  return Boolean(shown && !shown.absent && !onlyHere(shown.sha256) && shown.field === "image" && shown.width && shown.height)
}

/** Version number currently inspected by Focus `TakeDetails` and per-take reference lookup. */
export function resolveInspectedVersion(view: NodeRecord | undefined, cropping: boolean, files?: Pick<PageFiles, "get">): number | undefined {
  if (!view || !view.ui.here || view.ui.hereWords || view.asset?.timeline) return undefined
  if (cropping && canCropOwnImage(view)) return undefined
  const failedTake = viewedFailedVersion(view)
  const shown = shownOf(view)
  return failedTake?.number ?? files?.get(shown?.sha256)?.of?.number ?? shown?.number
}

/** Compact auto-from label: `<edit:image_1>` / `<plate:image_1>` -> `image_1`. */
export function compactAutoFrom(autoFrom: string): string {
  return stripRolePrefix(autoFrom.replace(/^<|>$/g, ""))
}

/** The ratio Auto makes, once nobody's words can ask for another. */
const autoRatio = (view: NodeRecord) => (view.ui.autoUnread ? undefined : view.ui.auto)

/** Auto, as what it makes: `Auto · 9:16 from first frame` (se-128) for tooltip, and compact `Auto · 9:16` for display. */
export const autoWords = (view: NodeRecord): string =>
  autoRatio(view) ? `Auto · ${ratioWords(autoRatio(view)!)}${view.ui.autoFrom ? ` from ${view.ui.autoFrom}` : ""}` : "Auto"

export const shortAutoWords = (view: NodeRecord): string =>
  autoRatio(view) ? `Auto · ${ratioWords(autoRatio(view)!)}` : "Auto"

export const compactAutoWords = (view: NodeRecord): string =>
  autoRatio(view)
    ? `Auto · ${ratioWords(autoRatio(view)!)}${view.ui.autoFrom ? ` · ${compactAutoFrom(view.ui.autoFrom)}` : ""}`
    : "Auto"

/** What a shape field makes with none set, past Auto: its default, else its first ratio, else 1:1. */
export function shapeFallback(field: ToolField): string {
  const fixedRatio = field.ratios?.find((ratio): ratio is string => typeof ratio === "string" && ratioOf(ratio) !== undefined)
  return typeof field.default === "string" && ratioOf(field.default) ? field.default : fixedRatio ?? "1:1"
}

/**
 * Pure single-authority derivation of `CardBody` surface mode, geometry, chrome visibility,
 * and root CSS classes.
 */
export function deriveCardViewModel(input: CardViewModelInput): CardViewModel {
  const { view, tools, drawn, hasRefs } = input
  const name = input.name ?? view.localName
  const asset = view.asset
  const here = Boolean(view.ui.here)
  const cut = isEdit(asset)
  const isEditingWords = Boolean(view.ui.hereWords)
  const isWatching = Boolean(watched(view))
  const shown = shownOf(view)
  const failedTake = here && !cut ? viewedFailedVersion(view) : null
  const editTargetImg = canResolveEditTarget(view) ? input.editTargetImg : null
  const canCropOwn = canCropOwnImage(view)
  const saving = here && shown?.field === "image" && onlyHere(shown.sha256)
  const canCrop = canCropOwn || Boolean(editTargetImg) || saving
  const isCropping = Boolean(input.cropping && canCrop && !saving)
  const canOutpaint = Boolean(asset?.tool)
  const savedEditFrame = parseEditFrame(valueIn(view, "edit_frame"))
  const savedFrameActive = Boolean(savedEditFrame && !isIdentityCrop(savedEditFrame))
  const framingEditTarget = Boolean(isCropping && editTargetImg)

  const frameAspect =
    framingEditTarget && editTargetImg
      ? editTargetImg.width / editTargetImg.height
      : here && isEditingWords && editTargetImg && savedFrameActive && savedEditFrame
        ? framePixelAspect(savedEditFrame, editTargetImg.width, editTargetImg.height)
        : view.ui.hereWords && input.pictureInFrame
          ? input.pictureInFrame.width / input.pictureInFrame.height
          : aspectOf(view)

  const framePixels = failedTake
    ? undefined
    : framingEditTarget && editTargetImg
      ? { width: editTargetImg.width, height: editTargetImg.height }
      : (shown?.field === "image" || shown?.field === "video") && shown.width && shown.height
        ? { width: shown.width, height: shown.height }
        : undefined

  const face = faceOf(view)
  const isTimeline = here && isVideoTimelineNode(view)
  // Belt-and-suspenders guard (Owner decision 2026-12-18): while watching a rendering/queued take,
  // prompts and draft parameter controls are NEVER editable. On the timeline a shot has its own words (`cl-1847`).
  const editing =
    here &&
    !isWatching &&
    !isTimeline &&
    (asset?.kind === "image" || (asset?.kind === "video" && !asset.timeline) || canDraftNewTake(asset)
      ? isEditingWords
      : asset?.timeline
        ? face === "edit"
        : Boolean(asset?.tool) || isEditingWords)

  const looking = here && asset?.kind !== "image" && !isEditingWords && paints(view, tools)
  // Under it: its fields and Render, or what it says (Status). Hidden while cropping or in Video Timeline/Director Chat.
  const under =
    here &&
    !isCropping &&
    !isTimeline &&
    Boolean(asset) &&
    !cut &&
    !failedTake &&
    (asset?.kind !== "image" || editing) &&
    !(asset?.kind === "video" && !asset.timeline && !editing)

  // Any other video plays on the same transport and track, its segments on it (cl-965).
  const plays = Boolean(asset?.kind === "video" && !asset.timeline && !editing && !failedTake && (!isWatching || (isFramed(asset) && partsMade(view))))

  // Its fields show under it, Render first (cl-938).
  const fielded =
    here &&
    !isCropping &&
    !isWatching &&
    !isTimeline &&
    Boolean(asset?.tool) &&
    (canDraftNewTake(asset)
      ? editing
      : (asset?.kind !== "image" || editing) && !(asset?.kind === "video" && !asset.timeline && !editing)) &&
    !looking

  const hasTakes = projectNodeTakes(view).hasTakes
  const showApproved = Boolean(
    here &&
      !isEditingWords &&
      asset?.pinned &&
      shown &&
      !shown.absent &&
      shown.number !== undefined &&
      shown.number === asset.approved,
  )

  const savedFrameDims =
    savedFrameActive && savedEditFrame
      ? editTargetImg
        ? computeFramePixels(savedEditFrame, editTargetImg.width, editTargetImg.height)
        : shown?.width && shown?.height
          ? computeFramePixels(savedEditFrame, shown.width, shown.height)
          : null
      : null

  const savedFramePill: SavedFramePill | null =
    here && editing && !isCropping && savedFrameActive && savedEditFrame
      ? {
          label: isOutpaintRect(savedEditFrame)
            ? savedEditFrame.preserve_interior
              ? "Expanded · picture kept"
              : "Expanded"
            : "Cropped",
          dimensions: savedFrameDims ? `${savedFrameDims.pxW}×${savedFrameDims.pxH}` : undefined,
          canAdjust: canCrop,
        }
      : null

  const showCorner = Boolean(drawn && asset && editing && !isTimeline)
  const inFrameMode: InFrameMode = !here || isTimeline
    ? "none"
    : asset?.kind === "text" && !asset.tool
      ? "text_asset"
      : !isWatching
        ? "in_frame"
        : "none"

  let surface: CardSurfaceMode
  if (cut) {
    surface = { kind: "video_editor", showSettings: Boolean(here && asset?.tool) }
  } else if (failedTake && asset) {
    surface = {
      kind: "failed_take",
      asset,
      version: failedTake,
      canEditDraft: canDraftNewTake(asset),
    }
  } else if (framingEditTarget && editTargetImg) {
    surface = {
      kind: "crop_edit_target",
      target: editTargetImg,
      canOutpaint,
      canInstantCrop: editTargetImg.targetName === name,
      initialRect: savedEditFrame,
    }
  } else if (isCropping && canCropOwn && shown?.width && shown?.height) {
    surface = {
      kind: "crop_own_image",
      shown: { ...shown, width: shown.width, height: shown.height },
      canOutpaint,
      initialRect: savedEditFrame,
    }
  } else if (asset?.kind === "image" && editing) {
    surface = { kind: "image_editing", editTarget: editTargetImg }
  } else if (asset?.kind === "image") {
    surface = { kind: "image_viewing", isWatching }
  } else if (isTimeline && view.ui.focusTab === "chat") {
    surface = { kind: "video_director_chat" }
  } else if (isTimeline) {
    surface = { kind: "video_timeline", isWatching }
  } else if (asset?.kind === "video" && editing) {
    surface = { kind: "video_editing" }
  } else if (asset?.kind === "video") {
    surface = { kind: "video_playing", plays, isWatching }
  } else if (asset?.kind === "text" && !asset.tool) {
    surface = { kind: "text_note" }
  } else if (asset?.kind === "text") {
    surface = { kind: "text_tool", editing, isWatching }
  } else {
    surface = { kind: "media_card", editing, isWatching }
  }

  const framed = here && isFramed(asset) && !isTimeline
  const footerRoom =
    cut || isCropping || isTimeline || framed
      ? 0
      : fielded
        ? 220
        : view.ui.slowOpen
          ? 160
          : 0

  const cardClassName = [
    "card",
    "focus-card",
    hasRefs && "has-refs",
    !hasTakes && "has-no-takes",
    showApproved && "showing-approved",
    here && "here",
    cut && "edits",
    framed && "framed",
    isTimeline && "planning",
    !isTimeline && plays && "plays",
  ]
    .filter(Boolean)
    .join(" ")

  const showTakeDetails = Boolean(here && !isCropping && !isEditingWords && !cut && !isTimeline)

  return {
    surface,
    kind: kindOf(view),
    here,
    cut,
    editing,
    isEditingWords,
    isWatching,
    plays,
    canCrop,
    saving,
    isCropping,
    fitted: !failedTake && asset?.kind !== "text",
    frameAspect,
    framePixels,
    savedEditFrame,
    savedFramePill,
    inFrameMode,
    showCorner,
    showFocusActions: !cut && !isTimeline,
    showToolLine: Boolean(here && !isCropping && !isTimeline && asset && !cut && (asset.tool ? isEditingWords : wantsModel(asset))),
    showTakeDetails,
    inspectedVersion: showTakeDetails ? (failedTake?.number ?? shown?.number) : undefined,
    showShapeLine: Boolean(here && !isCropping && !isTimeline && !cut && asset && asset.kind !== "image" && !isEditingWords && !looking),
    // A Timeline's older cuts have a place of their own (`AssetsPanel`).
    showTakesRail: Boolean(here && !cut && asset && (asset.kind !== "text" || asset.tool)),
    showStandaloneSlowNotice: Boolean(here && !isCropping && !isTimeline && asset && !under && view.ui.slowOpen),
    showUnder: Boolean(under && asset),
    showUnderBody: Boolean(asset && (asset.kind !== "text" || asset.tool)),
    showBar: Boolean(asset && asset.kind !== "image" && !editing && !isTimeline),
    showAssetEdit: Boolean(
      !isWatching &&
        !looking &&
        !isTimeline &&
        asset?.tool &&
        (canDraftNewTake(asset) ? editing : asset.kind !== "image" || editing),
    ),
    showStatus: !looking,
    hasRefs,
    hasTakes,
    showApproved,
    footerRoom,
    cardClassName,
    framed,
    edits: here && cut,
  }
}

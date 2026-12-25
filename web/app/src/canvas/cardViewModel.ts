import type { Asset, ErrorBody, Tool, ToolField, VersionPrefix } from "../api/calcifer"
import {
  type CropRect,
  framePixelAspect,
  framePixels as computeFramePixels,
  isIdentityCrop,
  isOutpaintRect,
  parseEditFrame,
} from "./cropMath"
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
import { landedOf, placingOf, type NodeRecord, type Placing } from "./state"
import { canDraftNewTake, projectNodeTakes } from "./takeOrder"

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
  readonly label: "Outpaint · Interior locked" | "Edit frame" | "Crop frame"
  readonly dimensions?: string
  readonly canAdjust: boolean
}

export type InFrameMode = "text_asset" | "in_frame" | "none"

/**
 * Mutually-exclusive primary surface modes for `CardBody`, in strict precedence order:
 * `video_editor` > `placing` > `failed_take` > `crop_edit_target` > `crop_own_image`
 * > `image_editing` > `image_viewing` > `video_editing` > `video_playing`
 * > `text_note` > `text_tool` > `media_card`.
 */
export type CardSurfaceMode =
  | { readonly kind: "video_editor"; readonly showSettings: boolean }
  | { readonly kind: "placing"; readonly media: Placing["media"]; readonly stage: Placing["stage"] }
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
  | {
      readonly kind: "video_editing"
      readonly showLeadIn: boolean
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
  readonly draftCount: number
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
  /** The take shown is a crop not saved yet: it can be cropped again once it is. */
  readonly savingCrop: boolean
  readonly isCropping: boolean
  readonly editMode: boolean
  readonly fitted: boolean
  readonly frameAspect: number
  readonly framePixels?: { readonly width: number; readonly height: number }
  readonly savedEditFrame: CropRect | null
  readonly savedFramePill: SavedFramePill | null
  readonly inFrameMode: InFrameMode
  readonly showLeadIn: boolean
  readonly showCorner: boolean
  readonly showFocusActions: boolean
  readonly showToolLine: boolean
  readonly showTakeDetails: boolean
  readonly inspectedVersion?: number
  readonly showShapeLine: boolean
  readonly refusedMessage?: string
  readonly showTakesRail: boolean
  readonly showStandaloneSlowNotice: boolean
  readonly showUnder: boolean
  readonly showUnderBody: boolean
  readonly showContinueFrom: boolean
  readonly showBar: boolean
  readonly showAssetEdit: boolean
  readonly showTakeName: boolean
  readonly showStatus: boolean
  readonly hasRefs: boolean
  readonly hasTakes: boolean
  readonly showApproved: boolean
  readonly footerRoom: number
  readonly cardClassName: string
}

/** Data attribute `data-kind` classifying a focused card's role. */
export function kindOf(view: NodeRecord): string {
  if (placingOf(view) || landedOf(view)) return "file"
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
      !placingOf(view) &&
      !view.asset?.timeline &&
      view.asset?.kind === "image" &&
      view.ui.hereWords,
  )
}

/** Whether `view` can enter crop/outpaint mode directly on its own displayed image take. */
export function canCropOwnImage(view: NodeRecord): boolean {
  if (
    !view.ui.here ||
    placingOf(view) ||
    view.asset?.timeline ||
    viewedFailedVersion(view) ||
    view.asset?.kind !== "image" ||
    view.ui.hereWords
  ) {
    return false
  }
  const shown = shownOf(view)
  return Boolean(shown && !shown.absent && shown.field === "image" && shown.width && shown.height)
}

/** Version number currently inspected by Focus `TakeDetails` and per-take reference lookup. */
export function resolveInspectedVersion(view: NodeRecord | undefined, cropping: boolean): number | undefined {
  if (!view || !view.ui.here || placingOf(view) || view.ui.hereWords || view.asset?.timeline) return undefined
  if (cropping && canCropOwnImage(view)) return undefined
  const failedTake = viewedFailedVersion(view)
  const shown = shownOf(view)
  return failedTake?.number ?? shown?.cut?.of ?? shown?.number
}

/** Compact auto-from label: `<edit:image_1>` / `<plate:image_1>` -> `image_1`. */
export function compactAutoFrom(autoFrom: string): string {
  return stripRolePrefix(autoFrom.replace(/^<|>$/g, ""))
}

/** The ratio Auto makes, once nothing can choose another. */
const autoRatio = (view: NodeRecord) => (view.ui.autoOpen ? undefined : view.ui.auto)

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
  const { view, tools, drawn, draftCount, hasRefs } = input
  const name = input.name ?? view.localName
  const asset = view.asset
  const here = Boolean(view.ui.here)
  const placing = placingOf(view)
  const cut = Boolean(asset?.timeline)
  const isEditingWords = Boolean(view.ui.hereWords)
  const isWatching = Boolean(watched(view))
  const shown = shownOf(view)
  const failedTake = here && !placing && !cut ? viewedFailedVersion(view) : null
  const editTargetImg = canResolveEditTarget(view) ? input.editTargetImg : null
  const canCropOwn = canCropOwnImage(view)
  const savingCrop = here && Boolean(shown?.cut)
  const canCrop = canCropOwn || Boolean(editTargetImg) || savingCrop
  const isCropping = Boolean(input.cropping && canCrop && !savingCrop)
  const canOutpaint = Boolean(asset?.tool)
  const savedEditFrame = parseEditFrame(valueIn(view, "edit_frame"))
  const savedFrameActive = Boolean(savedEditFrame && !isIdentityCrop(savedEditFrame))
  const framingEditTarget = Boolean(isCropping && editTargetImg)

  const frameAspect =
    framingEditTarget && editTargetImg
      ? editTargetImg.width / editTargetImg.height
      : here && isEditingWords && editTargetImg && savedFrameActive && savedEditFrame
        ? framePixelAspect(savedEditFrame, editTargetImg.width, editTargetImg.height)
        : aspectOf(view)

  const framePixels = failedTake
    ? undefined
    : framingEditTarget && editTargetImg
      ? { width: editTargetImg.width, height: editTargetImg.height }
      : (shown?.field === "image" || shown?.field === "video") && shown.width && shown.height
        ? { width: shown.width, height: shown.height }
        : undefined

  const face = faceOf(view)
  // Belt-and-suspenders guard (Owner decision 2026-12-18): while watching a rendering/queued take,
  // prompts and draft parameter controls are NEVER editable.
  const editing =
    here &&
    !isWatching &&
    (asset?.kind === "image" || (asset?.kind === "video" && !asset.timeline) || canDraftNewTake(asset)
      ? isEditingWords
      : asset?.timeline
        ? face === "edit"
        : Boolean(asset?.tool) || isEditingWords)

  const looking = here && asset?.kind !== "image" && !isEditingWords && paints(view, tools)
  // Under it: its fields and Render, or what it says (Status). Hidden while cropping.
  // Asset descriptions are intentionally omitted from the UI for now (Owner decision 2026-12-18).
  const under =
    here &&
    !isCropping &&
    Boolean(asset) &&
    !cut &&
    !failedTake &&
    (asset?.kind !== "image" || editing) &&
    !(asset?.kind === "video" && !asset.timeline && !editing)

  // Any other video plays on the same transport and track, its segments on it (cl-965).
  const plays = Boolean(asset?.kind === "video" && !asset.timeline && !editing && !failedTake && !isWatching && !placing)

  // Its fields show under it, Render first (cl-938).
  const fielded =
    here &&
    !isCropping &&
    !isWatching &&
    Boolean(asset?.tool) &&
    (canDraftNewTake(asset)
      ? editing
      : (asset?.kind !== "image" || editing) && !(asset?.kind === "video" && !asset.timeline && !editing)) &&
    !looking

  const hasTakes = projectNodeTakes(view, [], draftCount).hasTakes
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
              ? "Outpaint · Interior locked"
              : "Edit frame"
            : "Crop frame",
          dimensions: savedFrameDims ? `${savedFrameDims.pxW}×${savedFrameDims.pxH}` : undefined,
          canAdjust: canCrop,
        }
      : null

  const showLeadIn = Boolean(here && editing && view.ui.continuing)
  const showCorner = Boolean(drawn && asset && !placing && editing)
  const inFrameMode: InFrameMode = !here
    ? "none"
    : asset?.kind === "text" && !asset.tool
      ? "text_asset"
      : !isWatching
        ? "in_frame"
        : "none"

  let surface: CardSurfaceMode
  if (cut) {
    surface = { kind: "video_editor", showSettings: Boolean(here && asset?.tool) }
  } else if (placing) {
    surface = { kind: "placing", media: placing.media, stage: placing.stage }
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
  } else if (asset?.kind === "video" && editing) {
    surface = { kind: "video_editing", showLeadIn }
  } else if (asset?.kind === "video") {
    surface = { kind: "video_playing", plays, isWatching }
  } else if (asset?.kind === "text" && !asset.tool) {
    surface = { kind: "text_note" }
  } else if (asset?.kind === "text") {
    surface = { kind: "text_tool", editing, isWatching }
  } else {
    surface = { kind: "media_card", editing, isWatching }
  }

  const footerRoom =
    cut || isCropping
      ? 0
      : fielded
        ? (asset?.kind === "image" || asset?.kind === "video") && !asset.timeline
          ? 320
          : 220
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
    view.ui.hot && "hot",
    cut && "edits",
    plays && "plays",
  ]
    .filter(Boolean)
    .join(" ")

  const showTakeDetails = Boolean(here && !isCropping && !placing && !isEditingWords && !cut)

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
    savingCrop,
    isCropping,
    editMode: Boolean(editTargetImg),
    fitted: !failedTake && asset?.kind !== "text",
    frameAspect,
    framePixels,
    savedEditFrame,
    savedFramePill,
    inFrameMode,
    showLeadIn,
    showCorner,
    showFocusActions: !placing && !cut,
    showToolLine: Boolean(here && !isCropping && asset?.tool && !placing && (isEditingWords || cut)),
    showTakeDetails,
    inspectedVersion: showTakeDetails ? (failedTake?.number ?? shown?.number) : undefined,
    showShapeLine: Boolean(here && !isCropping && asset && asset.kind !== "image" && !isEditingWords && !placing && !looking),
    refusedMessage: view.ui.refused || undefined,
    showTakesRail: Boolean(here && asset && (asset.kind !== "text" || asset.tool)),
    showStandaloneSlowNotice: Boolean(here && !isCropping && asset && !under && view.ui.slowOpen),
    showUnder: Boolean(under && asset),
    showUnderBody: Boolean(asset && (asset.kind !== "text" || asset.tool)),
    showContinueFrom: Boolean(editing && asset?.kind === "video" && !asset.timeline),
    showBar: Boolean(asset && asset.kind !== "image" && !editing),
    showAssetEdit: Boolean(
      !isWatching &&
        !looking &&
        asset?.tool &&
        (canDraftNewTake(asset) ? editing : asset.kind !== "image" || editing),
    ),
    showTakeName: Boolean(asset && asset.kind !== "image" && !isEditingWords),
    showStatus: !looking,
    hasRefs,
    hasTakes,
    showApproved,
    footerRoom,
    cardClassName,
  }
}

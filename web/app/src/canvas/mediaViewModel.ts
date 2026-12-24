import type { MainFile, Tool } from "../api/calcifer"
import type { IconName } from "../ui/Icon"
import { fieldsOf } from "./controls"
import { faceOf, hexOf, makes, makingRun, shownOf, valuesOf, watched, type Shown } from "./shown"
import { clearWatchOverlay, glimpseOf, isOnItsWay, placingOf, type GlimpseFrame, type NodeRecord } from "./state"
import { lineOf } from "./text"

/** What a file's `orbit` metadata says: how far one pass turns, which way, and whether its last frame meets its first. */
export interface OrbitMeta {
  readonly degrees: number
  readonly direction: "cw" | "ccw"
  readonly loops: boolean
}

const DEFAULT_ORBIT: OrbitMeta = { degrees: 360, direction: "cw", loops: true }

/** Pure parser mirroring `Orbit.tsx`'s `orbitOf` without pulling in React/DOM modules. */
export function readOrbitMeta(shown: { metadata?: Record<string, unknown> } | null | undefined): OrbitMeta | null {
  const said = shown?.metadata?.orbit
  if (!said || typeof said !== "object") return null
  const held = said as Record<string, unknown>
  const degrees = typeof held.degrees === "number" && held.degrees > 0 ? held.degrees : DEFAULT_ORBIT.degrees
  return { degrees, direction: held.direction === "ccw" ? "ccw" : "cw", loops: held.loops !== false }
}

/** What a click plays: a file here over Range, or from the machine that has it or is still making it. */
export type Source = { readonly path: string } | { readonly run: number; readonly output: string }

/** Active playable media kinds handled by `Player`. */
export type MediaField = "video" | "audio"

/** Where an opened glimpse was playing, by its run's number: the take that run makes plays on from there. */
export interface Playhead {
  readonly run: number
  readonly at: number
}

/** Pre-decoded neighbor image metadata kept warm for `BufferedImage`. */
export interface BufferedImageData {
  readonly near: Shown
  readonly neighbors: string[]
  readonly neighborPaths: Record<string, string>
}

// A project's file, by its hash. Anything else from a state isn't followed.
const FILE = /^files\/[0-9a-f]{64}(\.\w+)?$/

const GLYPHS: Record<string, IconName> = { image: "picture", video: "video", audio: "sound" }

/** User-facing message for an absent file stored on another computer. */
export const absentStorageNote = (machine?: string | null): string =>
  machine ? `Stored on ${machine}` : "Stored on another computer"

/** Its bytes are in the project's files/, which the file route serves, so a person can download it. */
export const downloadable = (file: Pick<MainFile, "path" | "absent">): boolean => !file.absent && FILE.test(file.path)

/** Resolves the playable source for a card's video/audio output, or null when unplayable or handled by a video glimpse. */
export function sourceOf(view: NodeRecord, shown: Shown | null): Source | null {
  const asset = view.asset
  if (!asset || placingOf(view)) return null
  if (!shown && asset.kind === "video") {
    const run = watched(view)?.run ?? (view.ui.viewed === undefined ? asset.making?.[0] : undefined)
    const glimpse = glimpseOf(view)
    // What of it landed here plays on its glimpse; before any has, straight from its machine.
    if (run) return glimpse?.media === "video" && glimpse.number === run ? null : { run, output: "video" }
  }
  if (shown?.field !== "video" && shown?.field !== "audio") return null
  if (!shown.absent) return FILE.test(shown.path) ? { path: shown.path } : null
  return shown.machine && shown.run ? { run: shown.run, output: shown.output } : null
}

/** The active run number associated with a card's frame while making or while an output is arriving. */
export function activeMediaRun(view: NodeRecord, arriving?: number): number | undefined {
  return isOnItsWay(view) ? makingRun(view) : arriving
}

/** Playback props shared by `active_player` and non-video `glimpse` states so Focus Play stays wired. */
export interface ActivePlayerParams {
  readonly projectId: string
  readonly field: MediaField
  readonly source: Source
  readonly path?: string
  readonly machine?: { readonly project: string; readonly run: number; readonly output: string }
  readonly sound?: { readonly project: string; readonly sha256: string }
  readonly playsOn?: number
  readonly backdrop?: Shown
  readonly backdropOpen: boolean
  readonly absentNote?: string
  readonly fps: number
}

/** Mutually-exclusive primary visual state for `<Media>`, in strict precedence order. */
export type MediaPrimaryState =
  | {
      readonly kind: "glimpse"
      readonly glimpse: GlimpseFrame
      readonly failed: boolean
      readonly open: boolean
      readonly player?: ActivePlayerParams
      readonly imageBuffer?: BufferedImageData
    }
  | { readonly kind: "local_preview"; readonly url: string }
  | { readonly kind: "orbit_video"; readonly path: string; readonly shown: Shown; readonly orbit: OrbitMeta }
  | ({ readonly kind: "active_player" } & ActivePlayerParams)
  | {
      readonly kind: "buffered_image"
      readonly drawn: Shown | null
      readonly near: Shown
      readonly neighbors: string[]
      readonly neighborPaths: Record<string, string>
    }
  | { readonly kind: "frame_picture"; readonly shown: Shown; readonly open: boolean }
  | { readonly kind: "text_answer"; readonly words: string; readonly version?: number; readonly writing: boolean }
  | { readonly kind: "absent_file"; readonly machine?: string; readonly imageBuffer?: BufferedImageData }
  | { readonly kind: "timeline_cover"; readonly sha256: string }
  | { readonly kind: "blank_words"; readonly words: string }
  | { readonly kind: "blank_empty"; readonly note?: string; readonly glyph?: IconName }

export type MakingBackdropKind = "none" | "making_media" | "made_from"

/** Complete, pure view-model derived for `<Media>` without any React or DOM dependencies. */
export interface MediaViewModel {
  readonly primary: MediaPrimaryState
  readonly makingBackdrop: MakingBackdropKind
  readonly showFullShimmer: boolean
  readonly showLatentPreview: boolean
  readonly renderProgress?: number
  readonly showImageEditAction: boolean
  readonly showOrbitBadge: boolean
  readonly hasImageReference: boolean
  readonly slid: boolean
  readonly blank: boolean
  readonly run?: number
  readonly classNames: string
}

export interface MediaStateInput {
  readonly view: NodeRecord
  readonly projectId: string | null
  readonly tools: Map<string, Tool>
  readonly arriving?: number
  readonly writing?: string
  readonly playhead?: Playhead | null
  readonly fileUrl?: (projectId: string, path: string) => string
}

function imageBufferFor(asset: NodeRecord["asset"], nearImage: Shown | null, drawnImage: Shown | null): BufferedImageData | undefined {
  if (!nearImage) return undefined
  const imageVersions = (asset?.prefixes ?? []).filter((v) => v.main?.field === "image")
  const imageAt = imageVersions.findIndex((v) => v.main?.sha256 === nearImage.sha256)
  const localMain = (v: (typeof imageVersions)[number] | undefined) => (v?.main && !v.main.absent ? v.main : null)
  const adjacent = [1, -1, 2, -2].flatMap((offset) => {
    const next = localMain(imageVersions[imageAt + offset])
    return next ? [next.sha256] : []
  })
  const neighbors = nearImage.absent || nearImage === drawnImage ? adjacent : [nearImage.sha256, ...adjacent]
  const neighborPaths: Record<string, string> = {}
  for (const version of imageVersions) {
    const main = localMain(version)
    if (main) neighborPaths[main.sha256] = main.path
  }
  return { near: nearImage, neighbors, neighborPaths }
}

/**
 * Pure single-authority derivation of `<Media>` visual state and overlays.
 * Collapses all overlapping visual-mode booleans into one mutually-exclusive `MediaPrimaryState`
 * plus orthogonal overlay flags.
 */
export function deriveMediaState(input: MediaStateInput): MediaViewModel {
  const { view, projectId, tools, arriving, writing, playhead } = input
  const formatFileUrl = input.fileUrl ?? ((_pid: string, path: string) => path)
  const { asset } = view
  const placing = placingOf(view)
  const preview = view.ui.preview
  const isFocused = Boolean(view.ui.here)
  const isEditingWords = Boolean(view.ui.hereWords)
  const writingInFocus = isFocused && isEditingWords
  // Being worked on, a take can be played and scrubbed, unless its words are over it.
  const open = isFocused && !isEditingWords
  const unviewed = view.ui.viewed === undefined
  const shown = shownOf(view)
  const watch = watched(view)
  const watchingPending = watch !== undefined && watch.number === undefined
  const isImage = asset?.kind === "image"
  const isVisual = isImage || asset?.kind === "video"
  const pendingImage = isImage && watchingPending

  // Drawn: only the take shown once its file is here; never another in its place (cl-942).
  const nearImage = isImage ? (shown ?? shownOf({ ...view, render: clearWatchOverlay(view.render) })) : null
  const drawnImage = isImage && shown && !shown.absent ? shown : null
  // A dropped picture shows its own bytes for as long as it shows that file.
  const ownPreviewUrl =
    preview && (!preview.sha256 || !nearImage || hexOf(nearImage.sha256) === preview.sha256) ? preview.url : undefined
  const field = shown?.field ?? placing?.media ?? asset?.kind
  const here = shown && !shown.absent ? shown : null
  const isAbsentStored = Boolean(shown?.absent && arriving === undefined)

  const source = sourceOf(view, shown)
  const making = asset?.standing === "making"
  const onItsWay = isOnItsWay(view)
  const busy = onItsWay && (watchingPending || !shown)
  const run = activeMediaRun(view, arriving)
  const isWriting = writing !== undefined

  // What a render showed so far: only the run its frame is on's, never another take's (cl-945).
  const rawGlimpse = glimpseOf(view)
  const glimpse = rawGlimpse && (run === undefined || rawGlimpse.number === run) ? rawGlimpse : undefined
  const activeGlimpse =
    glimpse &&
    unviewed &&
    ((!shown && (making || asset?.failure)) ||
      (shown?.absent && arriving !== undefined && shown.run !== undefined && glimpse.number === shown.run))
      ? glimpse
      : undefined

  // A video whose file says `orbit` turns, not plays: open, a drag turns it from the file here.
  const orbit = field === "video" ? readOrbitMeta(shown) : null
  const orbitVideo =
    open && orbit && here && source && "path" in source && projectId
      ? { path: formatFileUrl(projectId, source.path), shown: here, orbit }
      : null

  const words = lineOf(valuesOf(view), asset ? fieldsOf(asset, tools) : [])
  // An Edit with no film yet is its first clip, and with no clip, what it's for.
  const clips = asset?.timeline?.tracks[0]?.clips
  const firstClip = clips?.find((clip) => clip.sha256 && !clip.missing)?.sha256 ?? undefined
  const hasTimeline = Boolean(asset?.timeline)
  const canMake = makes(view)
  const blank = !preview && !shown && !firstClip
  const slid = view.ui.slid !== undefined && view.ui.slid === shown?.number
  const imageBuffer = field === "image" && !ownPreviewUrl ? imageBufferFor(asset, nearImage, drawnImage) : undefined

  // An image or video being made at rest says what it's made from (cl-940, cl-947);
  // open on a take of it being made too (cl-945).
  const makingMedia =
    isVisual && !hasTimeline && onItsWay && asset?.rendering == null && canMake && (!isFocused || (watchingPending && !isEditingWords))
  const madeFrom =
    blank && busy && canMake && !hasTimeline && !isEditingWords && unviewed && !glimpse && !makingMedia && !isWriting
  const makingBackdrop: MakingBackdropKind = makingMedia ? "making_media" : madeFrom ? "made_from" : "none"

  const showFullShimmer = (busy || arriving !== undefined) && unviewed && !glimpse && !writingInFocus && !isWriting
  const showLatentPreview =
    (busy || (!isFocused && making && (!asset?.pinned || makingMedia))) &&
    run !== undefined &&
    unviewed &&
    !glimpse &&
    field !== "text"
  const renderProgress = busy && asset?.rendering != null ? asset.rendering : undefined
  const showImageEditAction = Boolean(isFocused && isImage && asset?.tool && !isEditingWords && !pendingImage && shown)
  const showOrbitBadge = Boolean(orbit && here && !open && !busy)
  const hasImageReference = Boolean(isImage && shown && !isEditingWords)

  const buildPlayerParams = (): ActivePlayerParams | undefined => {
    if (!open || !source || (field !== "video" && field !== "audio") || !projectId) return undefined
    const audioHere = field === "audio" ? here : null
    const isFileSource = "path" in source
    return {
      projectId,
      field,
      source,
      path: isFileSource ? formatFileUrl(projectId, source.path) : undefined,
      machine: isFileSource ? undefined : { ...source, project: projectId },
      sound: audioHere ? { project: projectId, sha256: audioHere.sha256 } : undefined,
      playsOn: isFileSource && here?.run !== undefined && playhead?.run === here.run ? playhead.at : undefined,
      backdrop: audioHere ?? undefined,
      backdropOpen: isFocused,
      absentNote: isAbsentStored ? absentStorageNote(shown?.machine) : undefined,
      fps: shown?.fps ?? 24,
    }
  }

  // Strict mutually-exclusive primary state precedence:
  // glimpse > local_preview > orbit_video > active_player > buffered_image > frame_picture > text_answer > absent_file > timeline_cover > blank_words > blank_empty
  let primary: MediaPrimaryState
  if (activeGlimpse) {
    // When a making/arriving video has an image glimpse, <Glimpse> does not attach a playback controller,
    // so keep <Player> wired for Focus Play; suppress <Player> on video glimpses to avoid dual attach.
    const player = activeGlimpse.media !== "video" ? buildPlayerParams() : undefined
    primary = {
      kind: "glimpse",
      glimpse: activeGlimpse,
      failed: Boolean(asset?.failure) && !making && arriving === undefined,
      open: isFocused,
      ...(player ? { player } : {}),
      ...(imageBuffer ? { imageBuffer } : {}),
    }
  } else if (ownPreviewUrl) {
    primary = { kind: "local_preview", url: ownPreviewUrl }
  } else if (orbitVideo) {
    primary = { kind: "orbit_video", ...orbitVideo }
  } else {
    const playerParams = buildPlayerParams()
    if (playerParams) {
      primary = { kind: "active_player", ...playerParams }
    } else if (imageBuffer && !isAbsentStored) {
      primary = { kind: "buffered_image", drawn: drawnImage, ...imageBuffer }
    } else if (here && field !== "video" && field !== "image" && field !== "text") {
      primary = { kind: "frame_picture", shown: here, open: isFocused }
    } else if (field === "text" && asset?.tool && (isWriting ? !isFocused : Boolean(here))) {
      primary = {
        kind: "text_answer",
        words: writing ?? here?.text ?? "",
        version: isWriting ? undefined : here?.number,
        writing: isWriting,
      }
    } else if (isAbsentStored) {
      primary = { kind: "absent_file", machine: shown?.machine || undefined, imageBuffer }
    } else if (!shown && firstClip) {
      primary = { kind: "timeline_cover", sha256: firstClip }
    } else if (blank && words && makingBackdrop === "none" && !isWriting) {
      primary = { kind: "blank_words", words }
    } else {
      const emptyBlank = blank && !words
      const note = emptyBlank ? (clips ? "Drag videos and images here" : field === "file" ? "A file" : undefined) : undefined
      const glyph = emptyBlank && !clips && faceOf(view) === "edit" && !making && field ? GLYPHS[field] : undefined
      primary = { kind: "blank_empty", note, glyph }
    }
  }

  const classNames = [
    "media",
    activeGlimpse && "glimpsed",
    isImage && "image-asset",
    pendingImage && "pending-image",
    isImage && isEditingWords && "image-editing",
    writingInFocus && "writing",
    shown?.alpha && "alpha",
    slid && "slid",
    blank && "blank",
  ]
    .filter(Boolean)
    .join(" ")

  return {
    primary,
    makingBackdrop,
    showFullShimmer,
    showLatentPreview,
    renderProgress,
    showImageEditAction,
    showOrbitBadge,
    hasImageReference,
    slid,
    blank,
    run,
    classNames,
  }
}

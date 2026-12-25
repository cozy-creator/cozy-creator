import { type ReactNode, useEffect, useRef } from "react"
import { createPortal } from "react-dom"
import { useConnection } from "../app/Connection"
import { retireMedia } from "../app/media"
import { percentOf } from "../panels/format"
import { Icon } from "../ui/Icon"
import { useSignal } from "../ui/signal"
import { BufferedImage, cutStyle } from "./BufferedImage"
import { useCanvasStore } from "./context"
import { useFocusLayer } from "./FocusFrame"
import { clearGlimpsedAt, Glimpse } from "./media/Glimpse"
import { Answer, LatentPreview, MakingBackdrop, Progress, Said, useWords } from "./media/MakingBackdrop"
import { Player } from "./media/MediaPlayer"
import { clearArrivedMedia, FramePicture, Thumb } from "./media/Thumb"
import {
  absentStorageNote,
  activeMediaRun,
  deriveMediaState,
  type ActivePlayerParams,
  type MediaPrimaryState,
  type Playhead,
} from "./mediaViewModel"
import { OrbitView } from "./Orbit"
import { FPS } from "./ranges"
import { useArriving } from "./RunFace"
import { aspectOf } from "./shown"
import type { NodeRecord } from "./state"
import type { VideoPlayback } from "./timeline/Player"

export { downloadable, sourceOf, type Source } from "./mediaViewModel"
export { Answer, Ghosts, Spread, useWords, type SpreadPicture } from "./media/MakingBackdrop"
export { Player } from "./media/MediaPlayer"
export { Preview, Thumb, useHeldMedia, usePreview, WalkedFrames } from "./media/Thumb"

/** A project's view closed (its vault locked): what this page drew of it is forgotten, and what it's still asking for is let go. */
export function revokeProjectMedia(project: string) {
  retireMedia(project)
  clearArrivedMedia(project)
  clearGlimpsedAt(project)
}

interface MediaPrimarySlots {
  readonly pixels?: ReactNode
  readonly pixelsNote?: ReactNode
  readonly surface?: ReactNode
  readonly interactive?: ReactNode
}

interface MediaRenderContext {
  readonly view: NodeRecord
  readonly name: string
  readonly cardWidth: number
  readonly restWidth: number
  readonly focused: boolean
  readonly playhead: { current: Playhead | null }
  readonly setAspect: (aspect: number) => void
  readonly onShown: () => void
  readonly onVideoTime: (seconds: number) => void
  readonly playbackOf: (fps: number) => VideoPlayback
}

type MediaRendererMap = {
  readonly [K in MediaPrimaryState["kind"]]: (
    state: Extract<MediaPrimaryState, { kind: K }>,
    ctx: MediaRenderContext,
  ) => MediaPrimarySlots
}

const renderPlayer = (player: ActivePlayerParams, ctx: MediaRenderContext): ReactNode => (
  <Player
    key={JSON.stringify(player.source)}
    field={player.field}
    path={player.path}
    machine={player.machine}
    sound={player.sound}
    seek={ctx.view.ui.seek}
    onTime={player.field === "video" ? ctx.onVideoTime : undefined}
    auto={player.playsOn !== undefined}
    from={player.playsOn}
    controller={ctx.focused && player.field === "video" ? ctx.playbackOf(player.fps) : undefined}
  />
)

const MEDIA_RENDERERS: MediaRendererMap = {
  local_preview: (state, ctx) => ({
    pixels: (
      <img
        src={state.url}
        alt=""
        draggable={false}
        onLoad={(event) => {
          const { naturalWidth, naturalHeight } = event.currentTarget
          if (naturalWidth && naturalHeight) ctx.setAspect(naturalWidth / naturalHeight)
        }}
      />
    ),
  }),
  glimpse: (state, ctx) => ({
    // Keep BufferedImage mounted at the fixed slot #0 inside `.media-pixels` while an image glimpse arrives
    // so neighbor decode caches stay warm across buffered_image -> glimpse -> buffered_image transitions.
    pixels: state.imageBuffer ? (
      <BufferedImage
        sha256={null}
        neighborPaths={state.imageBuffer.neighborPaths}
        neighbors={state.imageBuffer.neighbors}
        onSize={ctx.setAspect}
        onShown={ctx.onShown}
      />
    ) : undefined,
    surface: (
      <Glimpse
        glimpse={state.glimpse}
        failed={state.failed}
        open={state.open}
        playhead={ctx.playhead}
        controller={ctx.focused && state.glimpse.media === "video" ? ctx.playbackOf(FPS) : undefined}
      />
    ),
    interactive: state.player ? renderPlayer(state.player, ctx) : undefined,
  }),
  orbit_video: (state, ctx) => ({
    interactive: (
      <OrbitView key={state.shown.sha256} path={state.path} shown={state.shown} orbit={state.orbit} name={ctx.name} />
    ),
  }),
  active_player: (state, ctx) => ({
    pixels: state.backdrop ? (
      <FramePicture
        key={state.backdrop.sha256}
        sha256={state.backdrop.sha256}
        open={state.backdropOpen}
        restWidth={ctx.restWidth}
        onSize={ctx.setAspect}
        onShown={ctx.onShown}
      />
    ) : undefined,
    pixelsNote: !state.backdrop && state.absentNote ? <span className="media-note">{state.absentNote}</span> : undefined,
    interactive: renderPlayer(state, ctx),
  }),
  buffered_image: (state, ctx) => ({
    pixels: (
      <BufferedImage
        sha256={state.drawn?.sha256 ?? null}
        originalPath={state.drawn?.path}
        cut={state.drawn?.cut}
        neighborPaths={state.neighborPaths}
        neighbors={state.neighbors}
        onSize={ctx.setAspect}
        onShown={ctx.onShown}
      />
    ),
    pixelsNote: state.own && state.drawn?.cut && (
      <img src={state.own} alt="" draggable={false} decoding="sync" style={cutStyle(state.drawn.cut)} />
    ),
  }),
  frame_picture: (state, ctx) => ({
    pixels: (
      <FramePicture
        key={state.shown.sha256}
        sha256={state.shown.sha256}
        open={state.open}
        restWidth={ctx.restWidth}
        onSize={ctx.setAspect}
        onShown={ctx.onShown}
      />
    ),
  }),
  text_answer: (state) => ({
    pixels: <Answer words={state.words} version={state.version} writing={state.writing} />,
  }),
  absent_file: (state, ctx) => ({
    // BufferedImage stays directly in `slots.pixels` (matching `buffered_image`) so React preserves its
    // decoded neighbor cache across `buffered_image <-> absent_file` take switches without remounting.
    pixels: state.imageBuffer ? (
      <BufferedImage
        sha256={null}
        neighborPaths={state.imageBuffer.neighborPaths}
        neighbors={state.imageBuffer.neighbors}
        onSize={ctx.setAspect}
        onShown={ctx.onShown}
      />
    ) : undefined,
    pixelsNote: <span className="media-note">{absentStorageNote(state.machine)}</span>,
  }),
  timeline_cover: (state, ctx) => ({
    pixels: <Thumb sha256={state.sha256} cardWidth={ctx.cardWidth} />,
  }),
  blank_words: (state, ctx) => ({
    surface: <Said words={state.words} view={ctx.view} name={ctx.name} />,
  }),
  blank_empty: (state) => {
    if (state.note) return { surface: <span className="media-note">{state.note}</span> }
    if (state.glyph) return { surface: <span className="blank-glyph"><Icon name={state.glyph} /></span> }
    return {}
  },
}

function renderMediaPrimary(primary: MediaPrimaryState, ctx: MediaRenderContext): MediaPrimarySlots {
  const renderer = MEDIA_RENDERERS[primary.kind] as (
    state: MediaPrimaryState,
    context: MediaRenderContext,
  ) => MediaPrimarySlots
  return renderer(primary, ctx)
}

export function Media({
  view,
  name,
  cardWidth,
  restWidth = cardWidth,
  children,
}: {
  view: NodeRecord
  name: string
  cardWidth: number
  restWidth?: number
  children?: ReactNode
}) {
  const { client } = useConnection()
  const store = useCanvasStore()
  const layer = useFocusLayer()
  const onTop = (node: ReactNode) => (layer?.overlay ? createPortal(node, layer.overlay) : node)
  const focused = useSignal(store.focusedName) === name
  const tools = useSignal(store.tools)
  const arriving = useArriving(view)
  const run = activeMediaRun(view, arriving)
  const writing = useWords(view, run)
  // The take its glimpse was playing as, opened, landing: its player plays on from there.
  const playhead = useRef<Playhead | null>(null)

  const vm = deriveMediaState({
    view,
    projectId: store.projectId,
    tools,
    arriving,
    writing,
    playhead: playhead.current,
    fileUrl: (projectId, path) => client.file(projectId, path),
  })

  const playsOn =
    vm.primary.kind === "active_player"
      ? vm.primary.playsOn
      : vm.primary.kind === "glimpse"
        ? vm.primary.player?.playsOn
        : undefined
  useEffect(() => {
    if (playsOn !== undefined) playhead.current = null
  }, [playsOn])

  const slots = renderMediaPrimary(vm.primary, {
    view,
    name,
    cardWidth,
    restWidth,
    focused,
    playhead,
    setAspect: (aspect) => store.setAspect(name, aspect),
    onShown: () => store.showThumb(name),
    onVideoTime: (seconds) => store.patchUi(name, { scrub: seconds }),
    playbackOf: (fps) => store.playbackOf(name, fps),
  })

  return (
    <div
      className={vm.classNames}
      style={{ aspectRatio: aspectOf(view) }}
      onAnimationEnd={() => vm.slid && store.patchUi(name, { slid: undefined })}
    >
      <div className="media-pixels" data-image-reference={vm.hasImageReference ? "" : undefined}>
        {slots.pixels}
        {slots.pixelsNote}
      </div>
      {slots.surface}
      {vm.showFullShimmer && <div className="media-making" />}
      {vm.makingBackdrop !== "none" && (
        <MakingBackdrop kind={vm.makingBackdrop} view={view} name={name} run={vm.run} cardWidth={cardWidth} />
      )}
      {vm.showLatentPreview && vm.run !== undefined && <LatentPreview view={view} number={vm.run} />}
      {vm.renderProgress !== undefined && (
        <Progress fraction={vm.renderProgress} says="Rendering" count={`${percentOf(vm.renderProgress)}%`} rendering />
      )}
      {vm.showImageEditAction &&
        onTop(
          <button
            type="button"
            className="image-edit-action canvas-control"
            aria-label="Edit image"
            onClick={(event) => {
              event.stopPropagation()
              store.beginImageEdit(name)
            }}
          >
            Edit
          </button>,
        )}
      {vm.showOrbitBadge && (
        <span className="orbit-badge" title="An orbit. Open it, then drag to turn it.">
          <Icon name="orbit" />
        </span>
      )}
      {slots.interactive}
      {children}
    </div>
  )
}

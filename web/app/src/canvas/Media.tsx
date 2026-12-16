import { useQuery } from "@tanstack/react-query"
import { isControl } from "../ui/press"
import { createPortal } from "react-dom"
import { type CSSProperties, type PointerEvent, type ReactNode, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react"
import { parseLink, Player as MachinePlayer } from "../../../player/cozy-webrtc.js"
import type { Client } from "../api/client"
import { runFullQuery, runQuery } from "../api/queries"
import { type LatentWatch, watchLatent } from "../api/latents"
import { type HeldPreview, heldPreview } from "../api/thumbs"
import type { HeldMedia, Playback } from "../api/transport"
import { useConnection } from "../app/Connection"
import { mediaEpoch, retireMedia, useAskedImage } from "../app/media"
import type { MainFile } from "../api/calcifer"
import { useCanvasStore } from "./context"
import { clearWatchOverlay, type GlimpseFrame, glimpseOf, isRenderAsked, type NodeRecord, type NodeUiState, placingOf } from "./state"
import { fieldsOf } from "./controls"
import { Icon, type IconName } from "../ui/Icon"
import { tabShown, useSignal } from "../ui/signal"
import { aspectOf, faceOf, hexOf, makes, makingRun, sentPictures, type Shown, shownOf, valueIn, valuesOf, watched } from "./shown"
import { FPS, mentionRoleOf } from "./ranges"
import { chipWords, lineOf, mentionsIn, withMentions } from "./text"
import { isSelf } from "./versions"
import { streamedWords } from "./streamed"
import { OrbitView, orbitOf } from "./Orbit"
import { BufferedImage } from "./BufferedImage"
import { useFocusLayer } from "./FocusFrame"
import type { VideoPlayback } from "./timeline/Player"
import { useArriving } from "./RunFace"
import { UNSUPPORTED } from "./Unsupported"
import { percentOf } from "../panels/format"

const STRIP_FRAMES = 8
/** How long the pointer rests on a video before its preview plays: one passing over on its way somewhere starts nothing. */
const PREVIEW_AFTER_MS = 250

/** What's been up: coming back on screen is no arrival, and fades nothing. */
const arrived = new Set<string>()

/** What an open box draws of a sound: as wide as Calcifer draws one. */
const FULL = 2048
/** A video's frames each, wherever a strip is drawn at rest: a box's hover, a clip. */
const STRIP_WIDTH = 256

const mediaKey = (project: string | null, key: string) => `${project ?? ""}\0${key}`
/** A project's view closed (its vault locked): what this page drew of it is forgotten, and what it's still asking for is let go. */
export function revokeProjectMedia(project: string) {
  retireMedia(project)
  const prefix = `${project}\0`
  for (const key of arrived) if (key.startsWith(prefix)) arrived.delete(key)
  for (const key of glimpsedAt.keys()) if (key.startsWith(prefix)) glimpsedAt.delete(key)
}

/**
 * A thumbnail Calcifer keeps in the project, made as its file landed (cl-982): with no width, what the canvas and every list draw of a
 * picture or a video. Asked for as every file is (`useAskedImage`).
 */
export function Thumb({
  sha256,
  cardWidth,
  strip,
  wave,
  exact,
  className,
  frame,
  pulse,
  onSize,
  onShown,
}: {
  sha256: string
  cardWidth: number
  strip?: number
  /** A video's sound as a waveform, rather than its picture. */
  wave?: boolean
  /** `cardWidth` is the size wanted, not a card's: a small strip stays small. */
  exact?: boolean
  className?: string
  frame?: number
  /** Its frame pulses, faintly, until it's drawn, as a picture's does (cl-982). */
  pulse?: boolean
  onSize?: (aspect: number) => void
  onShown?: () => void
}) {
  const { client } = useConnection()
  const store = useCanvasStore()
  const [loaded, setLoaded] = useState<string>()
  const projectId = store.projectId
  const width = exact ? cardWidth : strip ? STRIP_WIDTH : undefined
  const drawn = mediaKey(projectId, `${sha256}:${width ?? "picture"}`)
  const path = projectId ? client.thumb(projectId, sha256, width, strip, wave) : undefined
  const image = useAskedImage(projectId, sha256, path, () => store.active && store.projectId === projectId)
  // A strip that can't be made leaves the poster under it as it was.
  if (image.failed) return strip || wave ? null : <span className="media-note">No preview</span>
  const waiting = pulse && loaded !== image.src ? <span className="thumb-wait" /> : null
  if (!image.src) return waiting
  return (
    <>
    {waiting}
    <img
      key={image.request}
      src={image.src}
      alt=""
      className={`${className ?? ""} ${arrived.has(drawn) ? "" : "arrives"}`}
      draggable={false}
      style={frame === undefined ? undefined : { transform: `translateX(${(-frame * 100) / (strip ?? 1)}%)` }}
      onError={image.onError}
      onLoad={(event) => {
        const { naturalWidth, naturalHeight } = event.currentTarget
        if (naturalWidth && naturalHeight) onSize?.(naturalWidth / naturalHeight)
        image.onLoad()
        arrived.add(drawn)
        setLoaded(event.currentTarget.src)
        onShown?.()
      }}
    />
    </>
  )
}

/**
 * Whether a video's preview plays: once the pointer has rested on it a moment. Only a pointer that moves counts, as a pan slides tiles under
 * one that doesn't; a finger has nothing to rest, and a held button is a drag. A wheel ends it, and so does a press, until the pointer leaves.
 */
/** A real unpressed mouse move onto a passive video, carried across its native overlay's mount. */
export interface PreviewHover {
  x: number
  y: number
  at: number
  signal: AbortSignal
}

export function usePreview(video: boolean, initialHover?: PreviewHover) {
  const [on, setOn] = useState(false)
  const resting = useRef<number | undefined>(undefined)
  const pressed = useRef(false)
  const target = useRef<HTMLElement | null>(null)
  const consumed = useRef<PreviewHover | undefined>(undefined)
  const visible = useSignal(tabShown)
  const hold = useCallback((element: HTMLElement | null) => { target.current = element }, [])
  const end = useCallback(() => {
    clearTimeout(resting.current)
    resting.current = undefined
    setOn(false)
  }, [])
  useEffect(() => () => clearTimeout(resting.current), [])
  useEffect(() => { if (!video || !visible) end() }, [video, visible, end])
  useEffect(() => {
    if (!initialHover) {
      if (consumed.current) { consumed.current = undefined; end() }
      return
    }
    if (consumed.current === initialHover) return
    consumed.current = initialHover
    if (!video || !visible || initialHover.signal.aborted) return
    const underPointer = () => {
      const element = target.current
      const hit = document.elementFromPoint(initialHover.x, initialHover.y)
      return Boolean(element && hit && element.contains(hit) && !isControl(hit))
    }
    initialHover.signal.addEventListener("abort", end, { once: true })
    if (resting.current === undefined && underPointer()) {
      resting.current = window.setTimeout(() => {
        if (!initialHover.signal.aborted && !pressed.current && underPointer()) setOn(true)
        else resting.current = undefined
      }, Math.max(0, PREVIEW_AFTER_MS - (performance.now() - initialHover.at)))
    }
    return () => { initialHover.signal.removeEventListener("abort", end); end() }
  }, [initialHover, video, visible, end])
  const leave = {
    ref: hold,
    onPointerLeave() {
      pressed.current = false
      end()
    },
  }
  if (!video || !visible) return { on: false, hover: leave }
  return {
    on,
    hover: {
      ...leave,
      onPointerMove(event: PointerEvent<HTMLElement>) {
        if (event.pointerType === "touch" || event.buttons || pressed.current || resting.current !== undefined) return
        resting.current = window.setTimeout(() => setOn(true), PREVIEW_AFTER_MS)
      },
      onPointerDown() {
        pressed.current = true
        end()
      },
      // Seen on the way down: the canvas's pan takes the wheel before it could come back up.
      onWheelCapture: end,
    },
  }
}

/** `path`'s URL for a `<video>` that shows it (`show`, Transport.media): asked of Calcifer in pieces, it holds no connection as it plays,
 *  loops and seeks (cl-1220). Undefined until it's given; the last let go once the next is drawn in its place, its element emptied first
 *  (cl-1314). */
export function useHeldMedia(path: string | undefined): HeldMedia | undefined {
  const { client } = useConnection()
  const [held, setHeld] = useState<{ path: string; media: HeldMedia } | null>(null)
  useEffect(() => {
    if (!path) return
    let live = true
    void client.transport.media(path).then((media) => {
      if (live) setHeld({ path, media })
      else media.release()
    }, () => {})
    return () => {
      live = false
    }
  }, [client, path])
  useEffect(() => () => held?.media.release(), [held])
  return held && held.path === path ? held.media : undefined
}

/**
 * A video's preview over its poster: a few seconds from the poster's frame on, silent and looping, which Calcifer made once as the file
 * landed. Nothing loads before the hover, it shows from its first frame, and it goes with the hover or with its tile. One asked for before
 * it's made waits for it (`heldPreview`).
 */
export function Preview({ sha256 }: { sha256: string }) {
  const { client } = useConnection()
  const store = useCanvasStore()
  const [playing, setPlaying] = useState(false)
  const [held, setHeld] = useState<HeldMedia>()
  const element = useRef<HTMLVideoElement>(null)
  const asking = useRef<HeldPreview>(undefined)
  const projectId = store.projectId
  useEffect(() => {
    if (!projectId) return
    const preview = (asking.current = heldPreview(client.transport, projectId, sha256, client.preview(projectId, sha256), setHeld))
    return () => preview.stop()
  }, [client, projectId, sha256])
  useEffect(() => () => held?.release(), [held])
  const src = held?.url
  // Its bytes and decoder go with it, not when it's collected.
  useEffect(() => {
    const el = element.current
    if (!el || !held) return
    held.show(el)
    el.play().catch(() => {})
    return () => {
      el.removeAttribute("src")
      el.load()
    }
  }, [held])
  if (!src) return null
  return (
    <video
      ref={element}
      className={`preview ${playing ? "on" : ""}`}
      aria-hidden
      muted
      loop
      playsInline
      disablePictureInPicture
      onPlaying={() => setPlaying(true)}
      onError={(event) => {
        if (event.currentTarget.error?.code === MediaError.MEDIA_ERR_NETWORK) return
        setHeld(undefined)
        asking.current?.failed()
      }}
    />
  )
}

/** A video's frames walked across, one picture from Calcifer, so no `<video>` opens until it's clicked. */
export function WalkedFrames({ sha256, cardWidth, at }: { sha256: string; cardWidth: number; at: number }) {
  return <Thumb sha256={sha256} cardWidth={cardWidth} strip={STRIP_FRAMES} frame={Math.min(STRIP_FRAMES - 1, Math.floor(at * STRIP_FRAMES))} className="strip" />
}

/** What a click plays: a file here over Range, or from the machine that has it or is still making it. */
type Source = { path: string } | { run: number; output: string }

// A project's file, by its hash. Anything else from a state isn't followed.
const FILE = /^files\/[0-9a-f]{64}(\.\w+)?$/

/** Its bytes are in the project's files/, which the file route serves, so a person can download it. */
export const downloadable = (file: Pick<MainFile, "path" | "absent">) => !file.absent && FILE.test(file.path)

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

/** Straight from the machine: `play` says where and signs a cap for this output alone, and the shared browser player follows it. */
async function fromMachine(client: Client, source: { project: string; run: number; output: string }, el: HTMLMediaElement, signal: AbortSignal, failed: (why: string) => void): Promise<Playback> {
  const [name, index] = source.output.split("/")
  const answer = await client.play({ project: source.project, run: source.run }, name, Number(index ?? 0))
  signal.throwIfAborted()
  const player = new MachinePlayer(el, parseLink(new URL(answer.url).hash))
  let stopping = false
  player.addEventListener("status", (event) => {
    const { state, detail } = (event as CustomEvent<{ state: string; detail: string }>).detail
    if (state === "error" && !stopping) failed(detail)
  })
  return {
    stop() {
      stopping = true
      player.close()
      el.pause()
      el.removeAttribute("src")
      el.load()
    },
  }
}

/** What a double-click can show large: the file itself, here or on its machine, and nothing that's only words. */
export function viewable(view: NodeRecord | undefined): boolean {
  const shown = view ? shownOf(view) : null
  if (!view || !shown || view.ui.hereWords) return false
  return shown.field === "image" ? !shown.absent && FILE.test(shown.path) : shown.field === "video" && Boolean(sourceOf(view, shown))
}

/** Played on click, or at once with `auto`: a file Calcifer serves, by its API path, asked of it in pieces (cl-1220), or one straight from a machine. */
/** `controller`: in Focus, the one transport and track drive it (cl-965), so it has no controls of its own, and a file opens at once to show
 *  its own frame at its own size, not the poster's small one stretched over it (cl-1080; Paul, 11-16). */
export function Player({ field, path, machine, sound, seek, auto, from, onTime, controller }: { field: string; path?: string; machine?: { project: string; run: number; output: string }; sound?: { project: string; sha256: string }; seek?: NodeUiState["seek"]; auto?: boolean; from?: number; onTime?(seconds: number): void; controller?: VideoPlayback }) {
  const { client, stream } = useConnection()
  const [state, setState] = useState<"idle" | "waiting" | "playing" | "unplayable">("idle")
  const [why, setWhy] = useState("This browser can't play it")
  const [converted, setConverted] = useState(false)
  const soundProject = sound?.project
  const soundSha = sound?.sha256
  const element = useRef<HTMLVideoElement & HTMLAudioElement>(null)
  const stopRef = useRef<() => void>(() => {})
  const wanted = useRef<number | null>(from ?? null)
  const asked = useRef(seek?.ask ?? 0)
  const shows = Boolean(controller) && path !== undefined
  // Opened only to show its frame, until a play or a seek is asked.
  const onlyShown = useRef(shows && !auto)
  const [drawn, setDrawn] = useState(false)
  const sourceKey = JSON.stringify([path ?? null, machine?.project ?? null, machine?.run ?? null, machine?.output ?? null, soundProject ?? null, soundSha ?? null])
  const [prevSource, setPrevSource] = useState(sourceKey)

  // Reset player state synchronously during render when source props change so effects never fire a spurious open() on the new source.
  if (prevSource !== sourceKey) {
    setPrevSource(sourceKey)
    setConverted(false)
    setDrawn(false)
    setWhy("This browser can't play it")
    setState(auto || shows ? "waiting" : "idle")
  }
  useLayoutEffect(() => {
    onlyShown.current = shows && !auto
    wanted.current = from ?? null
  }, [sourceKey])

  // Closed, it drives nothing.
  useEffect(() => {
    if (state === "idle" || state === "unplayable") controller?.attach(null)
  }, [state, controller])
  // Its transport opens it: to play, or to show the frame a scrub asked for.
  useEffect(() => {
    if (!controller) return
    controller.start = () => {
      onlyShown.current = false
      setState((now) => (now === "idle" ? "waiting" : now))
    }
    return () => {
      controller.start = () => {}
      controller.attach(null)
    }
  }, [controller])
  // Asked to play at once: once it's there, so React's second mount in development doesn't stop it.
  useEffect(() => {
    if (auto) {
      onlyShown.current = false
      setState("waiting")
    }
  }, [auto])
  // In Focus, at once, to show its frame: so too.
  useEffect(() => {
    if (shows) setState((now) => (now === "idle" ? "waiting" : now))
  }, [shows])

  // Calcifer came back: what was playing reloads where it was.
  useEffect(
    () =>
      stream.subscribe((event) => {
        const el = element.current
        if (event.type !== "hello" || !el?.getAttribute("src") || !el.error) return
        const at = el.currentTime
        el.load()
        el.currentTime = at
        el.play().catch(() => {})
      }),
    [stream],
  )

  // A piece of the cut was clicked: from there, starting if it hasn't.
  useEffect(() => {
    if (!seek || seek.ask === asked.current) return
    asked.current = seek.ask
    onlyShown.current = false
    wanted.current = seek.at
    if (element.current) element.current.currentTime = seek.at
    setState((now) => (now === "idle" ? "waiting" : now))
  }, [seek])

  const active = state === "waiting" || state === "playing"
  useEffect(() => {
    if (!active) return
    const waiting = new AbortController()
    let playback: Playback | null = null
    const failed = (reason: string) => {
      setWhy(reason)
      setState("unplayable")
    }
    const close = () => {
      waiting.abort()
      playback?.stop()
      playback = null
    }
    const stop = () => {
      close()
      setState((now) => (now === "unplayable" ? now : "idle"))
    }
    stopRef.current = stop
    const el = element.current
    if (!el) return stop()
    // Every video in every tab plays at once: a file asked of Calcifer in pieces holds no connection to it (cl-1220; Paul,
    // 11-18: "why can't I have all 3 videos playing at the same time?").
    // A sound this browser can't decode plays Calcifer's FLAC copy of it (its `preview`), asked for as every preview is: one still being
    // made waits for its `thumb` event, and one that can't be made can't be played.
    const copy = (project: string, sha256: string) => new Promise<Playback>((resolve, reject) => {
      let asked: HeldPreview | undefined, done = false
      const end = (then: () => void) => { if (done) return; done = true; asked?.stop(); then() }
      asked = heldPreview(client.transport, project, sha256, client.preview(project, sha256), (held) => {
        if (done) return held.release()
        end(() => {
          held.show(el)
          resolve({ stop: () => held.release() })
        })
      }, () => end(() => reject(new Error("This browser can't play it"))))
      // Unavailable already, it was told so before it was held.
      if (done) asked.stop()
      waiting.signal.addEventListener("abort", () => end(() => reject(waiting.signal.reason)), { once: true })
    })
    const open = async () => {
      if (path === undefined) return fromMachine(client, machine!, el, waiting.signal, failed)
      return converted && soundProject && soundSha ? copy(soundProject, soundSha) : client.transport.play(path, el)
    }
    void open()
      .then((opened) => {
        if (waiting.signal.aborted) return opened.stop()
        playback = opened
        setState("playing")
        if (wanted.current !== null) el.currentTime = wanted.current
        wanted.current = null
        // Opened by a scrub, or to show its frame, it shows that frame and waits.
        if (controller?.attach(el) || onlyShown.current) return
        el.play().catch(() => {})
      })
      .catch((error: unknown) => {
        if (!waiting.signal.aborted) failed(error instanceof Error ? error.message : String(error))
      })
    return close
  }, [active, client, path, machine?.project, machine?.run, machine?.output, converted, soundProject, soundSha])

  if (state === "unplayable") return <span className="media-note over">{why}</span>
  if (state === "idle") {
    // Its transport has the Play.
    if (controller) return null
    return (
      <button type="button" className="play canvas-control" aria-label="Play" onClick={() => setState("waiting")}>
        <Icon name="play" />
      </button>
    )
  }
  const Tag = field === "audio" ? "audio" : "video"
  return (
    <>
      <Tag
        ref={element}
        className={`live canvas-control ${field}`}
        data-looked-at={field === "video" ? "" : undefined}
        controls={!controller}
        playsInline={field === "video"}
        preload={shows ? "auto" : "none"}
        data-drawn={drawn || undefined}
        onLoadedData={() => setDrawn(true)}
        onEmptied={() => setDrawn(false)}
        onTimeUpdate={(event) => onTime?.(event.currentTarget.currentTime)}
        onSeeked={(event) => onTime?.(event.currentTarget.currentTime)}
        onClick={field === "video" && controller ? (event) => { event.stopPropagation(); controller.toggle() } : undefined}
        // Pause/end keeps the decoded video frame. Closing Focus releases the decoder and the file's bytes.
        onEnded={field === "video" ? undefined : () => stopRef.current()}
        onError={() => {
          const el = element.current
          // A browser without this file's audio codec can use a playable project-local copy.
          if (path !== undefined && el?.getAttribute("src") && el.error?.code !== MediaError.MEDIA_ERR_NETWORK && stream.health.get().state === "live") {
            if (soundProject && soundSha && !converted && (el.error?.code === MediaError.MEDIA_ERR_DECODE || el.error?.code === MediaError.MEDIA_ERR_SRC_NOT_SUPPORTED)) {
              stopRef.current()
              setConverted(true)
              setState("waiting")
            } else setState("unplayable")
          }
        }}
      />
      {field === "audio" && <button type="button" className="stop canvas-control" aria-label="Stop" title="Stop" onClick={() => stopRef.current()}>
        <Icon name="stop" />
      </button>}
    </>
  )
}

const GLYPHS: Record<string, IconName> = { image: "picture", video: "video", audio: "sound" }

/** How far it's got, on the picture: a veil that moves and never reflows, and the one line it says. An Edit rendered here is a progress bar. */
function Progress({ veil = true, fraction, says, phase, rendering }: Way) {
  const percent = fraction === undefined ? undefined : percentOf(fraction)
  return (
    <div
      className={`prog ${fraction === undefined ? "unknown" : ""} ${phase ?? ""}`}
      {...(rendering ? { role: "progressbar", "aria-label": "Rendering", "aria-valuenow": percent ?? 0 } : {})}
    >
      {veil && <i style={percent === undefined ? undefined : { transform: `translateX(${percent - 100}%)` }} />}
      {says && <b>{says}</b>}
    </div>
  )
}

/** How far it's got, in one line: an import placed, or an Edit rendered here. */
interface Way {
  veil?: boolean
  fraction?: number
  phase?: string
  says?: string
  rendering?: boolean
}

/** What its run is making, faded under how far it's got (cr-282): the newest picture its machine made of the latents, watched while its run
 *  goes and this tab is seen (`watchLatent`, asked of Calcifer once for this and the board's card). The take replaces it. */
function LatentPreview({ view, number }: { view: NodeRecord; number: number }) {
  const { client } = useConnection()
  const store = useCanvasStore()
  const project = store.projectId
  const later = number !== view.run?.number
  const { data } = useQuery({ ...runQuery(client, project ?? "", number), enabled: Boolean(project && later) })
  const run = later ? data : view.run
  const running = run?.status === "in_progress" && run.machine_state !== "queued"
  const inView = useSignal(tabShown)
  const asking = running && inView
  const newest = run?.progress?.preview ?? 0
  const [shown, setShown] = useState<{ url: string; tag: string }>()
  const watch = useRef<LatentWatch>(undefined)
  useEffect(() => {
    if (!project) return
    const epoch = mediaEpoch(project)
    let url: string | undefined
    const watching = (watch.current = watchLatent(client, project, number, (picture) => {
      if (!store.active || store.projectId !== project || mediaEpoch(project) !== epoch) return
      if (url) URL.revokeObjectURL(url)
      url = URL.createObjectURL(picture.blob)
      setShown({ url, tag: picture.tag })
    }))
    return () => {
      watching.stop()
      watch.current = undefined
      if (url) URL.revokeObjectURL(url)
      setShown(undefined)
    }
  }, [client, store, project, number])
  useEffect(() => watch.current?.wanted(asking), [asking, project, number])
  useEffect(() => watch.current?.newest(newest), [newest, project, number])
  if (!shown || !project || !store.active) return null
  return (
    <div className="latent-preview" data-preview={shown.tag}>
      <img src={shown.url} alt="" draggable={false} />
    </div>
  )
}

/** The words a text tool's run `number` has written so far, from its record as the events stream keeps it (`project-run`), while it
 *  writes them and until its version lands (xs-209). */
export function useWords(view: NodeRecord, number: number | undefined): string | undefined {
  const { client } = useConnection()
  const store = useCanvasStore()
  const project = store.projectId
  const text = Boolean(view.asset?.tool && view.asset.kind === "text" && number !== undefined)
  const { data } = useQuery({ ...runQuery(client, project ?? "", number ?? 0), enabled: Boolean(project) && text })
  return text ? streamedWords(data ?? (view.run?.number === number ? view.run : undefined)) : undefined
}

/** A tool's words, to read and select. While they are written, the end stays in view once it was read to there. */
export function Answer({ words, version, writing }: { words: string; version?: number; writing: boolean }) {
  const box = useRef<HTMLDivElement>(null)
  const atEnd = useRef(true)
  useLayoutEffect(() => {
    const held = box.current
    if (held && writing && atEnd.current) held.scrollTop = held.scrollHeight
  }, [words, writing])
  return (
    <div
      ref={box}
      className="answer"
      data-version={version}
      data-writing={writing ? "" : undefined}
      onScroll={(event) => {
        const held = event.currentTarget
        atEnd.current = held.scrollHeight - held.scrollTop - held.clientHeight < 24
      }}
    >
      {words}
    </div>
  )
}

/** The picture in a box's frame, one take's alone. At rest, as wide as it's drawn, in line with the rest. Open, its small thumbnail at once, the one
 *  its tile and its box at rest already have, scaled up, and its own resolution over it as soon as that's decoded. Another take's picture is
 *  never what stands in. */
function FramePicture({ sha256, open, restWidth, onSize, onShown }: { sha256: string; open: boolean; restWidth: number; onSize: (aspect: number) => void; onShown: () => void }) {
  const [full, setFull] = useState(false)
  if (full && !open) setFull(false)
  return (
    <>
      {open && !full && <Thumb sha256={sha256} cardWidth={restWidth} />}
      <Thumb
        sha256={sha256}
        cardWidth={open ? FULL : restWidth}
        exact={open}
        onSize={onSize}
        onShown={() => {
          if (open) setFull(true)
          onShown()
        }}
      />
    </>
  )
}

/** Words as a frame draws them, read only: each mention a chip, struck through when it names nothing or its tool can't use it, saying why. */
function Said({ words, view, name }: { words: string; view: NodeRecord; name: string }) {
  const store = useCanvasStore()
  const toolFields = store.toolFieldsOf(name)
  const chipOf = (mention: string) => {
    const gone = view.asset?.missing?.includes(mention) || (store.mentionOf(mention, name)?.gone ?? isSelf(mention))
    const unused = gone ? undefined : view.asset?.unused?.find((one) => one.mention === mention)?.why
    const role = mentionRoleOf(mention)
    const roleClass = role.kind === "edit" ? " edit" : role.kind === "slot" ? " slot" : ""
    return {
      className: `chip${roleClass} ${gone ? "missing" : unused ? UNSUPPORTED : ""}`.trim(),
      title: unused,
      ...(role.kind === "slot" ? { "data-slot": role.key } : {}),
    }
  }
  return (
    <p className="words">
      {withMentions(words).map((part, i) =>
        part.mention ? (
          <span key={i} {...chipOf(part.text.slice(1, -1))}>
            {chipWords(part.text.slice(1, -1), toolFields)}
          </span>
        ) : (
          part.text
        ),
      )}
    </p>
  )
}

/** Behind its words, faded, the pictures they mention, or `mentions`: one fills the frame, up to four tile it 2×2, up to nine 3×3. */
export function Ghosts({ name, view, mentions, cardWidth = 960 }: { name: string; view: NodeRecord; mentions?: string[]; cardWidth?: number }) {
  const store = useCanvasStore()
  useSignal(store.names)
  useSignal(store.tools)
  const pictures = view.asset ? store.mentionedPictures(name, mentions) : []
  const element = useRef<HTMLDivElement>(null)
  const [frame, setFrame] = useState<{ width: number; height: number }>()
  useLayoutEffect(() => {
    const parent = element.current?.parentElement
    if (view.asset?.kind !== "image" || !parent) {
      setFrame(undefined)
      return
    }
    const measure = () => {
      if (parent.clientWidth > 0 && parent.clientHeight > 0) {
        const width = parent.clientWidth
        const height = parent.clientHeight / 2
        setFrame((was) => (was && was.width === width && was.height === height ? was : { width, height }))
      }
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(parent)
    return () => observer.disconnect()
  }, [view.asset?.kind, Boolean(pictures.length)])
  if (!pictures.length) return null
  const side = Math.ceil(Math.sqrt(pictures.length))
  return (
    <div ref={element} className={`ghosts ${frame ? "fixed-image-references" : ""}`} data-image-reference={view.asset?.kind === "image" ? "" : undefined} style={{ "--side": side, ...(frame ? { width: frame.width, height: frame.height } : {}) } as CSSProperties} aria-hidden>
      {pictures.map((ghost) =>
        ghost.sha256 ? (
          <Thumb key={ghost.mention} sha256={ghost.sha256} cardWidth={cardWidth / side} />
        ) : (
          <svg key={ghost.mention} className={`ghost-blank ${ghost.making ? "making" : ""}`} data-mention={ghost.mention} viewBox={`0 0 ${100 * (ghost.shape ?? 1)} 100`} preserveAspectRatio="xMidYMid meet">
            <rect x="2" y="2" width={100 * (ghost.shape ?? 1) - 4} height="96" rx="3" />
          </svg>
        ),
      )}
    </div>
  )
}

/** A run's words in a box's prompt: what the binder sent as its text, each mention spelled as its box spells itself (binder.rs `prompt`). */
function askedIn(input: Record<string, unknown> | undefined, field: string): string | null {
  const said = input?.[field]
  const text = typeof said === "object" && said !== null ? (said as { text?: unknown }).text : said
  return typeof text === "string" ? text : null
}

/** A take being made, with nothing of it yet: behind its face (RunFace), what the words its run was asked mention, until it lands. Asked and
 *  not sent yet, it has no run: the box's own words are what's sent. */
function MadeFrom({ view, name, run, cardWidth }: { view: NodeRecord; name: string; run?: number; cardWidth: number }) {
  const { client } = useConnection()
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  const { data, isError } = useQuery({ ...runFullQuery(client, store.projectId ?? "", run ?? 0, 0), enabled: Boolean(store.projectId && run !== undefined) })
  const control = view.asset && fieldsOf(view.asset, tools).find((held) => held.type === "prompt")
  if (!control) return null
  const own = valueIn(view, control.field)
  const words = run === undefined || isError ? (typeof own === "string" ? own : null) : askedIn(data?.request?.input, control.field)
  if (!words?.trim()) return null
  return <Ghosts name={name} view={view} mentions={mentionsIn(words)} cardWidth={cardWidth} />
}

/** A picture laid out by `Spread`: its file, else a frame at its shape for one with nothing made yet. */
export interface SpreadPicture {
  key: string
  sha256?: string
  /** Width over height, while its file isn't read yet or for a frame. */
  shape?: number
  making?: boolean
}

/** How many rows `aspects` fill a frame of `frame` (width over height) best: each row an even share of the height, its pictures even shares
 *  of the width, each covering its cell, so the rows that crop them least, the fewest on a tie. */
function rowsFor(aspects: number[], frame: number): number {
  let best = 1
  let most = -1
  for (let rows = 1; rows <= aspects.length; rows++) {
    const per = Math.ceil(aspects.length / rows)
    let kept = 0
    for (let row = 0; row < rows; row++) {
      const these = aspects.slice(row * per, (row + 1) * per)
      const cell = (frame * rows) / Math.max(1, these.length)
      for (const aspect of these) kept += Math.min(aspect / cell, cell / aspect)
    }
    if (kept / aspects.length > most + 1e-6) [best, most] = [rows, kept / aspects.length]
  }
  return best
}

/** Every picture, filling its frame as large as they can (cl-949, Paul 11-12: "as large as possible in the background, full-bleed where
 *  possible"): side by side at full height when they fit, else the even grid that crops them least; never one picked. What's being made
 *  shows at rest (`Making`) and what's being written in Focus (`Backdrop`) lay out the same. */
export function Spread({ pictures, cardWidth, className }: { pictures: SpreadPicture[]; cardWidth: number; className?: string }) {
  const element = useRef<HTMLDivElement>(null)
  const [frame, setFrame] = useState(16 / 9)
  const [read, setRead] = useState<Record<string, number>>({})
  useLayoutEffect(() => {
    const held = element.current
    if (!held) return
    const measure = () => held.clientWidth > 0 && held.clientHeight > 0 && setFrame(held.clientWidth / held.clientHeight)
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(held)
    return () => observer.disconnect()
  }, [])
  if (!pictures.length) return null
  const rows = rowsFor(pictures.map((picture) => read[picture.key] ?? picture.shape ?? 1), frame)
  const per = Math.ceil(pictures.length / rows)
  const lines = Array.from({ length: rows }, (_, row) => pictures.slice(row * per, (row + 1) * per)).filter((line) => line.length)
  return (
    <div ref={element} className={`spread ${className ?? ""}`} data-rows={lines.length}>
      {lines.map((line, row) => (
        <div key={row} className="spread-row">
          {line.map((picture) => (
            <span key={picture.key} className="spread-picture" data-picture={picture.key}>
              {picture.sha256 ? (
                <Thumb sha256={picture.sha256} cardWidth={cardWidth / per} onSize={(aspect) => setRead((was) => (was[picture.key] === aspect ? was : { ...was, [picture.key]: aspect }))} />
              ) : (
                <svg className={`ghost-blank ${picture.making ? "making" : ""}`} viewBox={`0 0 ${100 * (picture.shape ?? 1)} 100`} preserveAspectRatio="xMidYMid meet">
                  <rect x="2" y="2" width={100 * (picture.shape ?? 1) - 4} height="96" rx="3" />
                </svg>
              )}
            </span>
          ))}
        </div>
      ))}
    </div>
  )
}

/** An image or a video being made, at rest (cl-940; cl-947 for a video's summary, Paul 11-12): the pictures its run reads, full-bleed,
 *  each at full height side by side, and the start of the words it was sent (an image's prompt, a Shot's summary) over a scrim, its
 *  mentions marked as the editor marks them. The run's own words and pictures, not the box's since; with no run yet, the box's own, which
 *  are what's sent. A preview of what it makes, when its package sends one, covers the pictures; the words stay. Inside its frame:
 *  nothing of it changes the box's size. */
function Making({ view, name, run, cardWidth }: { view: NodeRecord; name: string; run?: number; cardWidth: number }) {
  const { client } = useConnection()
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  useSignal(store.names)
  const { data, isError } = useQuery({ ...runFullQuery(client, store.projectId ?? "", run ?? 0, 0), enabled: Boolean(store.projectId && run !== undefined) })
  const control = view.asset && fieldsOf(view.asset, tools).find((held) => held.type === "prompt")
  if (!control) return null
  const own = valueIn(view, control.field)
  const asked = run !== undefined && !isError
  const words = asked ? askedIn(data?.request?.input, control.field) : typeof own === "string" ? own : null
  const sent = asked ? sentPictures(data?.request?.input) : undefined
  const pictures = sent ?? (words ? store.mentionedPictures(name, mentionsIn(words)).flatMap((ghost) => (ghost.sha256 ? [ghost.sha256] : [])) : [])
  if (!words?.trim() && !pictures.length) return null
  return (
    <div className="making" data-making={run ?? ""}>
      {pictures.length > 0 && (
        <div className="making-pictures" aria-hidden>
          <Spread pictures={pictures.map((sha256) => ({ key: sha256, sha256 }))} cardWidth={cardWidth} />
        </div>
      )}
      {words?.trim() && (
        <p className="making-words">
          {withMentions(words).map((part, i) => {
            if (!part.mention) return part.text
            const mention = part.text.slice(1, -1)
            const role = mentionRoleOf(mention)
            const cls = role.kind === "edit" ? "chip edit" : role.kind === "slot" ? "chip slot" : "chip"
            return (
              <span key={i} className={cls} {...(role.kind === "slot" ? { "data-slot": role.key } : {})}>
                {chipWords(mention, store.toolFieldsOf(name))}
              </span>
            )
          })}
        </p>
      )}
    </div>
  )
}

export function Media({ view, name, cardWidth, restWidth = cardWidth, children }: { view: NodeRecord; name: string; cardWidth: number; restWidth?: number; children?: ReactNode }) {
  const { client } = useConnection()
  const store = useCanvasStore()
  const layer = useFocusLayer()
  const onTop = (node: ReactNode) => (layer?.overlay ? createPortal(node, layer.overlay) : node)
  const { asset } = view
  const placing = placingOf(view)
  const preview = view.ui.preview
  const focused = useSignal(store.focusedName) === name
  // Being worked on, a take can be played and scrubbed, unless its words are over it.
  const open = Boolean(view.ui.here && !view.ui.hereWords)
  const shown = shownOf(view)
  const watch = watched(view)
  const pendingImage = asset?.kind === "image" && Boolean(watch && watch.number === undefined)
  // Drawn: only the take shown, as its takes and label say, once its file is here; never another in its place (cl-942). Its neighbours,
  // or those of what showed before a take was asked for, stay decoded.
  const nearImage = asset?.kind === "image" ? shown ?? shownOf({ ...view, render: clearWatchOverlay(view.render) }) : null
  const drawnImage = asset?.kind === "image" && shown && !shown.absent ? shown : null
  // A dropped picture shows its own bytes for as long as it shows that file: no copy of it is asked for, so nothing takes its place.
  const own = Boolean(preview && (!preview.sha256 || !nearImage || hexOf(nearImage.sha256) === preview.sha256))
  const field = shown?.field ?? placing?.media ?? asset?.kind
  const source = sourceOf(view, shown)
  const making = asset?.standing === "making"
  const onItsWay = making || Boolean(view.ui.queued) || isRenderAsked(view)
  const busy = onItsWay && (Boolean(watch && watch.number === undefined) || !shown)
  // Made, with its file still on its way here: it says so, as a render on its way does.
  const arriving = useArriving(view)
  const run = onItsWay ? makingRun(view) : arriving
  // Its run writing words: they show as they come, until its version lands with them (xs-209); open, under what it was asked (InFrame).
  const writing = useWords(view, run)
  // What a render showed so far: only the run its frame is on's, never another take's (cl-945).
  const rawGlimpse = glimpseOf(view)
  const glimpse = rawGlimpse && (run === undefined || rawGlimpse.number === run) ? rawGlimpse : undefined
  const here = shown && !shown.absent ? shown : null
  // A video whose file says `orbit` turns, not plays: open, a drag turns it from the file here.
  const orbit = field === "video" ? orbitOf(shown) : null
  const turning = open && orbit && here && source && "path" in source && store.projectId ? { path: client.file(store.projectId, source.path), orbit } : null
  const tools = useSignal(store.tools)
  const words = lineOf(valuesOf(view), asset ? fieldsOf(asset, tools) : [])
  const setAspect = (aspect: number) => store.setAspect(name, aspect)
  // An Edit with no film yet is its first clip, and with no clip, what it's for.
  const clips = asset?.timeline?.tracks[0]?.clips
  const firstClip = clips?.find((clip) => clip.sha256 && !clip.missing)?.sha256
  const imageVersions = (asset?.prefixes ?? []).filter((version) => version.main?.field === "image")
  const imageAt = imageVersions.findIndex((version) => version.main?.sha256 === nearImage?.sha256)
  const neighbors = [1, -1, 2, -2].flatMap((offset) => {
    const next = imageVersions[imageAt + offset]?.main
    return next && !next.absent ? [next.sha256] : []
  })
  const neighborPaths = Object.fromEntries(imageVersions.flatMap((version) => version.main && !version.main.absent ? [[version.main.sha256, version.main.path]] : []))

  const slid = view.ui.slid !== undefined && view.ui.slid === shown?.number
  const blank = !preview && !shown && !firstClip
  const glimpsed = Boolean(
    glimpse &&
    view.ui.viewed === undefined &&
    ((!shown && (making || asset?.failure)) ||
      (shown?.absent && arriving !== undefined && shown.run !== undefined && glimpse.number === shown.run)),
  )
  // The take its glimpse was playing as, opened, landing: its player plays on from there.
  const playhead = useRef<Playhead | null>(null)
  const playsOn = open && !glimpsed && source && "path" in source && here?.run !== undefined && playhead.current?.run === here.run ? playhead.current.at : undefined
  useEffect(() => {
    if (playsOn !== undefined) playhead.current = null
  }, [playsOn])
  // Its take being made, with nothing of it yet: what its words mention is behind its face.
  // An image or video being made at rest says what it's made from, in its frame (cl-940, cl-947), over what it shows; an image too, open on
  // a take of it being made (cl-945).
  const makingMedia = (!view.ui.here || (asset?.kind === "image" && Boolean(watch && watch.number === undefined) && !view.ui.hereWords)) && (asset?.kind === "image" || asset?.kind === "video") && !asset.timeline && onItsWay && asset.rendering == null && makes(view)
  const madeFrom = blank && busy && makes(view) && !asset?.timeline && !view.ui.hereWords && view.ui.viewed === undefined && !glimpse && !makingMedia && writing === undefined
  const glyph = blank && !words && !clips && faceOf(view) === "edit" && !making && field ? GLYPHS[field] : undefined
  // On its way, its face says so whole, unless a take is looked at, a glimpse of what it's making shows or its words are being written:
  // then along its bottom.
  const full = (busy || arriving !== undefined) && view.ui.viewed === undefined && !glimpse && !(view.ui.here && view.ui.hereWords) && writing === undefined
  return (
    <div className={`media ${glimpsed ? "glimpsed" : ""} ${asset?.kind === "image" ? "image-asset" : ""} ${pendingImage ? "pending-image" : ""} ${asset?.kind === "image" && view.ui.hereWords ? "image-editing" : ""} ${view.ui.here && view.ui.hereWords ? "writing" : ""} ${shown?.alpha ? "alpha" : ""} ${slid ? "slid" : ""} ${blank ? "blank" : ""}`} style={{ aspectRatio: aspectOf(view) }} onAnimationEnd={() => slid && store.patchUi(name, { slid: undefined })}>
      <div className="media-pixels" data-image-reference={asset?.kind === "image" && shown && !view.ui.hereWords ? "" : undefined}>
        {preview && (
          <img
            src={preview.url}
            alt=""
            draggable={false}
            onLoad={(event) => {
              const { naturalWidth, naturalHeight } = event.currentTarget
              if (naturalWidth && naturalHeight) setAspect(naturalWidth / naturalHeight)
            }}
          />
        )}
        {/* A video in Focus is its own frames at their own size (Player, OrbitView), nothing under them: never a thumbnail standing in
            before its first frame (Paul, 11-18: "Just display the video; delete this little 'fallback thumbnail'"). */}
        {nearImage && field === "image" && !own && <BufferedImage sha256={drawnImage?.sha256 ?? null} originalPath={drawnImage?.path} neighborPaths={neighborPaths} neighbors={nearImage.absent || nearImage === drawnImage ? neighbors : [nearImage.sha256, ...neighbors]} onSize={setAspect} onShown={() => store.showThumb(name)} />}
        {here && field !== "video" && field !== "image" && field !== "text" && <FramePicture key={here.sha256} sha256={here.sha256} open={Boolean(view.ui.here)} restWidth={restWidth} onSize={setAspect} onShown={() => store.showThumb(name)} />}
        {/* What a tool wrote, whole, to read and select (xs-204), and its words as they come (xs-209): one element, so it reads on. */}
        {(writing !== undefined ? !view.ui.here : Boolean(here)) && field === "text" && asset?.tool && <Answer words={writing ?? here?.text ?? ""} version={writing === undefined ? here?.number : undefined} writing={writing !== undefined} />}
        {shown?.absent && arriving === undefined && <span className="media-note">{shown.machine ? `Stored on ${shown.machine}` : "Stored on another computer"}</span>}
        {!shown && firstClip && <Thumb sha256={firstClip} cardWidth={cardWidth} />}
      </div>
      {blank && words && !madeFrom && !makingMedia && writing === undefined && <Said words={words} view={view} name={name} />}
      {blank && !words && clips && <span className="media-note">Drag videos and images here</span>}
      {blank && !words && field === "file" && <span className="media-note">A file</span>}
      {glyph && (
        <span className="blank-glyph">
          <Icon name={glyph} />
        </span>
      )}
      {glimpsed && glimpse && <Glimpse glimpse={glimpse} failed={Boolean(asset?.failure) && !making && arriving === undefined} open={Boolean(view.ui.here)} playhead={playhead} controller={focused && glimpse.media === "video" ? store.playbackOf(name, FPS) : undefined} />}
      {full && <div className="media-making" />}
      {madeFrom && <MadeFrom view={view} name={name} run={run} cardWidth={cardWidth} />}
      {makingMedia && <Making view={view} name={name} run={run} cardWidth={cardWidth} />}
      {/* At rest it keeps its size (cl-936): what's being made fades in over it, unless what it shows is approved; an image's covers its references (cl-940). */}
      {(busy || (!view.ui.here && making && (!asset?.pinned || makingMedia))) && run !== undefined && view.ui.viewed === undefined && !glimpse && field !== "text" && <LatentPreview view={view} number={run} />}
      {busy && asset?.rendering != null && <Progress fraction={asset.rendering} says={`Rendering ${percentOf(asset.rendering)}%`} rendering />}
      {/* What it can do is in Focus: at rest a box is its name, its picture, its tool and shape, and how its render goes (cl-932). */}
      {/* Over the frame in Focus, never zoomed with the picture (cl-1190). */}
      {view.ui.here && asset?.kind === "image" && asset.tool && !view.ui.hereWords && !pendingImage && shown && onTop(<button type="button" className="image-edit-action canvas-control" aria-label="Edit image" onClick={(event) => { event.stopPropagation(); store.beginImageEdit(name) }}>Edit</button>)}
      {turning && here && <OrbitView key={here.sha256} path={turning.path} shown={here} orbit={turning.orbit} name={name} />}
      {orbit && here && !open && !busy && (
        <span className="orbit-badge" title="An orbit. Open it, then drag to turn it.">
          <Icon name="orbit" />
        </span>
      )}
      {open && source && field && store.projectId && !turning && (
        <Player
          key={JSON.stringify(source)}
          field={field}
          path={"path" in source ? client.file(store.projectId, source.path) : undefined}
          machine={"run" in source ? { ...source, project: store.projectId } : undefined}
          sound={field === "audio" && here ? { project: store.projectId, sha256: here.sha256 } : undefined}
          seek={view.ui.seek}
          onTime={field === "video" ? (seconds) => store.patchUi(name, { scrub: seconds }) : undefined}
          auto={playsOn !== undefined}
          from={playsOn}
          controller={focused && field === "video" ? store.playbackOf(name, shown?.fps ?? 24) : undefined}
        />
      )}
      {children}
    </div>
  )
}

/** Where an opened glimpse was playing, by its run's number: the take that run makes plays on from there. */
interface Playhead {
  run: number
  at: number
}

/**
 * What a render has made so far, its newest revision here, over the box until its take lands, and kept dimmed when it fails. A video (a
 * shot's segments 1..k, joined) plays silent and looping at rest; opened, beside its beats or not, it waits with its controls, to play with
 * its sound and seek. A newer revision (1..k+1) loads where it was, playing on if it was.
 */
/** Where each run's glimpse last was, by its run and the revision it played: a newer revision of it starts there, however its box redrew. */
const glimpsedAt = new Map<string, { rev: number; at: number; playing: boolean }>()

function Glimpse({ glimpse, failed, open, playhead, controller }: { glimpse: GlimpseFrame; failed: boolean; open: boolean; playhead: { current: Playhead | null }; controller?: VideoPlayback }) {
  const { client } = useConnection()
  const store = useCanvasStore()
  const [src, setSrc] = useState<string>()
  // A video revision's URL (Transport.media), shown by its element; the one before let go once this one is drawn in its place, its element
  // emptied first if it still showed it (cl-1314).
  const [held, setHeld] = useState<Pick<HeldMedia, "show" | "release"> | null>(null)
  useEffect(() => () => held?.release(), [held])
  const element = useRef<HTMLVideoElement>(null)
  useLayoutEffect(() => {
    if (held && element.current) held.show(element.current)
  }, [held])
  const resume = useRef<{ at: number; playing: boolean } | null>(null)
  // The revision its element plays: the newest may still be on its way.
  const playing = useRef(0)
  const key = `${store.projectId ?? ""}\0${glimpse.run}`
  useEffect(() => {
    if (!store.projectId) { setSrc(undefined); return }
    let live = true
    const path = client.output({ project: store.projectId, run: glimpse.run }, glimpse.output, glimpse.index, glimpse.rev)
    void (glimpse.media === "video" ? client.transport.media(path) : client.transport.src(path).then((url) => ({ url, show() {}, release() {} }))).then((one) => {
      if (!live) return one.release()
      // Where it is now, else where it last was: its element redrawn, or a revision before still on its way.
      const el = element.current
      const was = glimpsedAt.get(key)
      resume.current = el?.currentSrc && !resume.current ? { at: el.currentTime, playing: !el.paused }
        : was && was.rev < glimpse.rev ? { at: was.at, playing: was.playing } : resume.current
      playing.current = glimpse.rev
      setHeld(one)
      setSrc(one.url)
    }, () => {})
    return () => {
      live = false
    }
  }, [client, store.projectId, key, glimpse.run, glimpse.output, glimpse.index, glimpse.rev, glimpse.media])
  // Its new revision starts where the last one was: set before its metadata, it is never read at 0 s in between.
  useLayoutEffect(() => {
    const el = element.current
    if (el && src && resume.current) el.currentTime = resume.current.at
  }, [src])
  useEffect(() => {
    const el = element.current
    if (!el) return
    if (!open) el.muted = true
    else if (!controller) el.muted = false
    if (open) el.pause()
    else void el.play().catch(() => {})
  }, [open, controller])
  // In Focus it plays on the one transport and track a finished take has (cl-965; Paul, 11-12), not the browser's controls.
  const drawn = Boolean(src)
  useEffect(() => {
    if (!open || !controller || !drawn) return
    controller.attach(element.current)
    return () => {
      controller.attach(null)
    }
  }, [open, controller, drawn])
  const heard = (el: HTMLVideoElement) => {
    // While a newer revision loads, its element is paused at 0 s: it is where and as it was, and a take landing then plays on from there.
    const now = resume.current ?? { at: el.currentTime, playing: !el.paused }
    playhead.current = open && now.playing ? { run: glimpse.number, at: now.at } : null
    if (el.readyState >= 1 && !resume.current) glimpsedAt.set(key, { rev: playing.current, at: el.currentTime, playing: !el.paused })
  }
  return (
    <div className={`glimpse ${failed ? "failed" : ""}`} data-label={glimpse.label ?? ""} data-rev={glimpse.rev}>
      {src &&
        (glimpse.media === "video" ? (
          <video
            ref={element}
            src={src}
            className={open ? "canvas-control" : undefined}
            data-looked-at={open ? "" : undefined}
            muted={controller ? undefined : !open}
            loop={!open}
            autoPlay={!open}
            controls={open && !controller}
            onClick={open && controller ? (event) => { event.stopPropagation(); controller.toggle() } : undefined}
            playsInline
            preload="auto"
            onLoadedMetadata={(event) => {
              const was = resume.current
              resume.current = null
              if (!was) return
              const el = event.currentTarget
              el.currentTime = Math.min(was.at, el.duration || was.at)
              if (was.playing) void el.play().catch(() => {})
            }}
            onTimeUpdate={(event) => heard(event.currentTarget)}
            onPause={(event) => heard(event.currentTarget)}
            onSeeked={(event) => heard(event.currentTarget)}
          />
        ) : (
          <img src={src} alt="" draggable={false} />
        ))}
      {glimpse.label && <span className="glimpse-label">{glimpse.label}</span>}
    </div>
  )
}

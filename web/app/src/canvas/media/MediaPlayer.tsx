import { useEffect, useLayoutEffect, useRef, useState } from "react"
import { parseLink, Player as MachinePlayer } from "../../../../player/cozy-webrtc.js"
import type { Client } from "../../api/client"
import { type HeldPreview, heldPreview } from "../../api/thumbs"
import type { Playback } from "../../api/transport"
import { useConnection } from "../../app/Connection"
import { Icon } from "../../ui/Icon"
import type { NodeUiState } from "../state"
import type { VideoPlayback } from "../timeline/Player"

/** Straight from the machine: `play` says where and signs a cap for this output alone, and the shared browser player follows it. */
async function fromMachine(
  client: Client,
  source: { project: string; run: number; output: string },
  el: HTMLMediaElement,
  signal: AbortSignal,
  failed: (why: string) => void,
): Promise<Playback> {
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

export interface PlayerProps {
  field: string
  path?: string
  machine?: { project: string; run: number; output: string }
  sound?: { project: string; sha256: string }
  seek?: NodeUiState["seek"]
  auto?: boolean
  from?: number
  onTime?(seconds: number): void
  /** Its first picture is drawn. */
  onDrawn?(video: HTMLVideoElement): void
  /** The page's own file can't be read any more. */
  onLost?(): void
  controller?: VideoPlayback
}

/** Played on click, or at once with `auto`: a file Calcifer serves, by its API path, asked of it in pieces (cl-1220), or one straight from a machine. */
/** `controller`: in Focus, the one transport and track drive it (cl-965), so it has no controls of its own, and a file opens at once to show
 *  its own frame at its own size, not the poster's small one stretched over it (cl-1080; Paul, 11-16). */
export function Player({ field, path, machine, sound, seek, auto, from, onTime, onDrawn, onLost, controller }: PlayerProps) {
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
  const sourceKey = JSON.stringify([
    path ?? null,
    machine?.project ?? null,
    machine?.run ?? null,
    machine?.output ?? null,
    soundProject ?? null,
    soundSha ?? null,
  ])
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
    const copy = (project: string, sha256: string) =>
      new Promise<Playback>((resolve, reject) => {
        let pending: HeldPreview | undefined
        let done = false
        const end = (then: () => void) => {
          if (done) return
          done = true
          pending?.stop()
          then()
        }
        pending = heldPreview(
          client.transport,
          project,
          sha256,
          client.preview(project, sha256),
          (held) => {
            if (done) return held.release()
            end(() => {
              held.show(el)
              resolve({ stop: () => held.release() })
            })
          },
          () => end(() => reject(new Error("This browser can't play it"))),
        )
        // Unavailable already, it was told so before it was held.
        if (done) pending.stop()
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
        onLoadedData={(event) => {
          setDrawn(true)
          if (field === "video") onDrawn?.(event.currentTarget)
        }}
        onEmptied={() => setDrawn(false)}
        onTimeUpdate={(event) => onTime?.(event.currentTarget.currentTime)}
        onSeeked={(event) => onTime?.(event.currentTarget.currentTime)}
        onClick={
          field === "video" && controller
            ? (event) => {
                event.stopPropagation()
                controller.toggle()
              }
            : undefined
        }
        // Pause/end keeps the decoded video frame. Closing Focus releases the decoder and the file's bytes.
        onEnded={field === "video" ? undefined : () => stopRef.current()}
        onError={() => {
          const el = element.current
          if (path?.startsWith("blob:") && el?.getAttribute("src")) return onLost?.()
          // A browser without this file's audio codec can use a playable project-local copy.
          if (
            path !== undefined &&
            el?.getAttribute("src") &&
            el.error?.code !== MediaError.MEDIA_ERR_NETWORK &&
            stream.health.get().state === "live"
          ) {
            if (
              soundProject &&
              soundSha &&
              !converted &&
              (el.error?.code === MediaError.MEDIA_ERR_DECODE ||
                el.error?.code === MediaError.MEDIA_ERR_SRC_NOT_SUPPORTED)
            ) {
              stopRef.current()
              setConverted(true)
              setState("waiting")
            } else setState("unplayable")
          }
        }}
      />
      {field === "audio" && (
        <button
          type="button"
          className="stop canvas-control"
          aria-label="Stop"
          title="Stop"
          onClick={() => stopRef.current()}
        >
          <Icon name="stop" />
        </button>
      )}
    </>
  )
}

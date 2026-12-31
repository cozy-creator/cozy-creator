// One player for every video in Focus (cl-965): the transport under it (play, where it is of how long, a scrubber, volume), and a track on a time
// ruler with a playhead. An Edit's track holds its clips (VideoEditor); a take's, its segments (Segments).
import { type CSSProperties, type ReactNode, useEffect } from "react"
import { Icon, type IconName } from "../../ui/Icon"
import { isTextInput } from "../../ui/press"
import { useSignal } from "../../ui/signal"
import { useCanvasStore } from "../context"
import { useFullScreen } from "../FullScreen"
import { playerMuted, playerVolume, setPlayerVolume, togglePlayerMute } from "./audio"
import { segmentsOf } from "../ranges"
import { marks, rulerLabel, timecode } from "./model"
import { type Playback, VideoPlayback } from "./playback"
import "./timeline.css"

export { type Playback, VideoPlayback }

/** Under the player, as under any video: play, where it is of how long, a scrubber across the whole of it, volume/mute, and at its right end
 *  full screen (cl-1080), whose frame can. */
export function Transport({
  playback,
  frames,
  fps,
  remember,
  pictured,
  pinFrame,
  said = timecode,
  seams,
  whole = frames,
  share = 0,
  silent,
}: {
  playback: Playback
  frames: number
  fps: number
  remember?: () => void
  pictured?: boolean
  pinFrame?: ReactNode
  /** How it says a time. */
  said?: (frame: number, fps: number) => string
  /** In a take's panel: where each of its segments after the first starts, as gaps in the line. */
  seams?: readonly number[]
  /** Of one whose later parts are still to come: how long it gets, and how far the next is. */
  whole?: number
  share?: number
  /** It has no sound. */
  silent?: boolean
}) {
  const frame = useSignal(playback.frame)
  const playing = useSignal(playback.playing)
  const volume = useSignal(playerVolume)
  const muted = useSignal(playerMuted)
  const screen = useFullScreen(true)
  const store = useCanvasStore()
  useEffect(() => (playing ? store.holdStill() : undefined), [store, playing])
  const last = Math.max(0, frames - 1)
  const effectiveMuted = muted || volume === 0
  const shownVolume = effectiveMuted ? 0 : volume
  const volumeIcon: IconName = effectiveMuted ? "volumeMute" : volume < 0.5 ? "volumeLow" : "volume"

  // Keep shortcuts out of text fields.
  useEffect(() => {
    const key = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey || event.repeat) return
      if (isTextInput(event.target, { includeSelect: true })) return
      if (remember && !event.shiftKey && event.key.toLowerCase() === "b") {
        event.preventDefault()
        remember()
        return
      }
      if (event.key.toLowerCase() !== "m") return
      event.preventDefault()
      togglePlayerMute()
    }
    document.addEventListener("keydown", key)
    return () => document.removeEventListener("keydown", key)
  }, [remember])

  const scrub = (
    <input className="tl-scrub" type="range" aria-label="Scrub" min={0} max={last} step={1} value={Math.min(frame, last)} disabled={!frames} onChange={(event) => playback.seek(Number(event.target.value))} />
  )
  return (
    <div className="tl-transport canvas-control" data-playing={playing || undefined}>
      <button type="button" className="tb tl-go" aria-label={playing ? "Pause" : "Play"} title={playing ? "Pause (Space)" : "Play (Space)"} disabled={!frames} onClick={() => playback.toggle()}>
        <Icon name={playing ? "pause" : "play"} />
      </button>
      <span className="tl-time" aria-label="Playhead">
        {said(Math.min(frame, frames), fps)} <span className="tl-of">/ {said(whole, fps)}</span>
      </span>
      {seams ? (
        <span className="tl-line">
          {segmentsOf(seams, whole).map(([start, end], i, all) => {
            const made = start < frames
            const next = !made && (i === 0 || all[i - 1][0] < frames)
            const filled = made ? (frame - start) / (end - start) : next ? share : 0
            return (
              <i key={start} data-part={made ? undefined : next ? "in_progress" : "pending"} style={{ flexGrow: end - start }}>
                <b style={{ width: `${Math.max(0, Math.min(1, filled)) * 100}%` }} />
              </i>
            )
          })}
          <span style={{ width: `${(whole ? frames / whole : 1) * 100}%` }}>{scrub}</span>
        </span>
      ) : scrub}
      {pinFrame}
      {remember && <button type="button" className="tb tl-go" aria-label="Remember this view" title="Remember this view (B)" aria-keyshortcuts="b" disabled={!pictured}
        onPointerDown={event => event.preventDefault()} onClick={remember}>
        <Icon name="picture" />
      </button>}
      <div className="tl-audio">
        <button
          type="button"
          className="tb tl-mute"
          aria-label={effectiveMuted ? "Unmute" : "Mute"}
          title={silent ? "It has no sound" : effectiveMuted ? "Unmute (M)" : "Mute (M)"}
          disabled={silent}
          onClick={togglePlayerMute}
        >
          <Icon name={volumeIcon} />
        </button>
        <input
          className="tl-vol"
          type="range"
          aria-label="Volume"
          disabled={silent}
          aria-valuetext={`${Math.round(shownVolume * 100)}%`}
          min={0}
          max={1}
          step={0.01}
          value={shownVolume}
          style={{ "--vol": `${Math.round(shownVolume * 100)}%` } as CSSProperties}
          onPointerDown={(event) => event.stopPropagation()}
          onClick={(event) => event.stopPropagation()}
          onChange={(event) => setPlayerVolume(Number(event.target.value))}
        />
      </div>
      {screen && <FullScreenButton full={screen.full} toggle={screen.toggle} className="tb tl-full" />}
    </div>
  )
}

/** Full screen, or back: a transport's, an orbit's. */
export function FullScreenButton({ full, toggle, className }: { full: boolean; toggle(): void; className: string }) {
  return (
    <button type="button" className={className} aria-label={full ? "Exit full screen" : "Full screen"} title={full ? "Exit full screen (F)" : "Full screen (F)"} onClick={toggle}>
      <Icon name={full ? "windowed" : "fullscreen"} />
    </button>
  )
}

/** Where the playhead is on a track drawn `scale` pixels a frame. */
export function Playhead({ playback, scale }: { playback: Playback; scale: number }) {
  const frame = useSignal(playback.frame)
  return <div className="tl-playhead" data-frame={frame} style={{ transform: `translateX(${frame * scale}px)` }} />
}

/** Time along the top, labelled where the labels have room; only what's in view (`from` to `to`, in pixels) is drawn. */
export function Ruler({ frames, scale, width, fps, from, to }: { frames: number; scale: number; width: number; fps: number; from: number; to: number }) {
  const { major, minor } = marks(scale, fps)
  const first = Math.max(0, Math.floor(from / scale / major) * major)
  const last = Math.min(frames, Math.ceil(to / scale / major) * major)
  const labels: number[] = []
  for (let frame = first; frame <= last; frame += major) labels.push(frame)
  return (
    <div className="tl-ruler" style={{ "--minor": `${minor * scale}px`, "--major": `${major * scale}px`, width } as CSSProperties}>
      {labels.map((frame) => (
        <span key={frame} className="tl-mark" style={{ transform: `translateX(${frame * scale}px)` }}>
          {rulerLabel(frame, fps)}
        </span>
      ))}
    </div>
  )
}

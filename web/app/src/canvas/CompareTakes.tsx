import { type CSSProperties, memo, type PointerEvent, type RefObject, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from "react"
import { useSearchParams } from "react-router-dom"
import type { Asset } from "../api/calcifer"
import { useConnection } from "../app/Connection"
import { useTo } from "../app/project"
import { Icon } from "../ui/Icon"
import { here } from "../ui/inPlace"
import { type Signal, useSignal } from "../ui/signal"
import type { CanvasStore, NodeRecord } from "./CanvasStore"
import { type Candidate, candidateKey, type Comparison, candidates, comparisonQuery, endOf, nominalFrame, readComparison, resolvePins, stepTime } from "./compare"
import { useComparisonPlayback } from "./comparePlayback"
import { useCanvasStore } from "./context"
import { shownOf, takeScope } from "./shown"
import { playerMuted, playerVolume } from "./timeline/audio"
import "./CompareTakes.css"

// Keep review state for the lifetime of this canvas, never in the project or browser storage.
const lastReview = new WeakMap<CanvasStore, Comparison>()

/** Opens take `number` beside another of its box. Null: there's none to hold it against. */
export function useCompare(view: NodeRecord, number: number | undefined): (() => void) | null {
  const store = useCanvasStore()
  const [, setQuery] = useSearchParams()
  const asset = view.asset
  const version = asset?.prefixes?.find((take) => take.number === number)
  const file = shownOf(view)
  if (!asset || !version?.id || !file?.path || file.absent || !["image", "video"].includes(file.field)) return null
  const all = candidates([asset])
  const scope = asset.fields?.character ? takeScope(view) : null
  const sheet = asset.fields?.character ? (file.output === "face" ? "face" : "body") : undefined
  const scopedIds = scope ? new Set(scope.versions.map((v) => v.id)) : null
  const others = scope
    ? all.filter((take) => scopedIds!.has(take.id) && take.sheet === sheet)
    : all
  const guide = others.find((take) => take.id === version.id && take.sha256 === file.sha256)
  if (!guide) return null
  const peers = others.filter((take) => (scope ? take.id !== guide.id && take.sha256 !== guide.sha256 : candidateKey(take) !== candidateKey(guide)))
  if (!peers.length) return null
  return () => {
    const playback = file.field === "video" ? store.playbackOf(asset.name, file.fps ?? 24) : null
    if (playback?.playing.get()) playback.toggle()
    const at = playback ? playback.frame.get() / playback.fps : 0
    const kept = lastReview.get(store)
    if (kept && kept.pins[0].id === guide.id && kept.pins[0].sha256 === guide.sha256) {
      const sameFrame = playback && playback.frame.get() === Math.floor(kept.at * playback.fps + 1e-8)
      setQuery(comparisonQuery({ ...kept, at: playback ? (sameFrame ? kept.at : at) : kept.at }), { replace: true })
      return
    }
    const second = peers.at(-1)
    setQuery(comparisonQuery({ pins: second ? [guide, second] : [guide], times: [], at }), { replace: true })
  }
}

export function CompareButton({ view, number }: { view: NodeRecord; number: number }) {
  const open = useCompare(view, number)
  return open && <button type="button" className="tb" aria-haspopup="dialog" onClick={open}>Compare</button>
}

/** A CLI link can open over Wander without first visiting, marking seen, or editing a node. */
export function CompareTakes({ assets, project }: { assets: Asset[]; project: string }) {
  const [query, setQuery] = useSearchParams()
  const initial = readComparison(query)
  const close = () => {
    const next = new URLSearchParams(query)
    for (const key of ["compare", "sha256", "at", "cursor"]) next.delete(key)
    setQuery(next, { replace: true })
  }
  return <Review key={query.toString()} assets={assets} project={project} initial={initial} close={close} />
}

function Review({ assets, project, initial, close }: { assets: Asset[]; project: string; initial: Comparison | null; close(): void }) {
  const store = useCanvasStore()
  const to = useTo()
  const dialog = useRef<HTMLDivElement>(null)
  const [pins, setPins] = useState(initial?.pins ?? [])
  const all = useMemo(() => candidates(assets), [assets])
  const takes = useMemo(() => resolvePins(all, pins), [all, pins])
  const [single, setSingle] = useState("")
  const [zoom, setZoom] = useState(1)
  const [center, setCenter] = useState("50% 50%")
  const [measured, setMeasured] = useState<Record<string, number>>({})
  const [audio, setAudio] = useState<string | null>(() => playerMuted.get() ? "" : null)
  const [copiedLink, setCopiedLink] = useState(false)
  const playback = useComparisonPlayback(initial?.at ?? 0)
  const { time, seek, playing, videos } = playback
  useLayoutEffect(() => {
    const previous = document.activeElement
    dialog.current?.focus({ preventScroll: true })
    return () => {
      if (previous instanceof HTMLElement) requestAnimationFrame(() => {
        if (previous.isConnected && document.activeElement === document.body) previous.focus({ preventScroll: true })
      })
    }
  }, [])
  const finish = () => {
    const at = time.get()
    if (takes?.length && initial) {
      lastReview.set(store, { pins, times: initial.times, at })
      const name = store.focusedName.get()
      const asset = name && store.get(name)?.asset
      const guide = takes[0]
      if (asset && guide.file.field === "video" && asset.prefixes?.some((take) => take.id === guide.id)) {
        const player = store.playbackOf(asset.name, guide.file.fps ?? 24)
        if (player.length.get() && at < player.length.get() / player.fps) player.seek(Math.floor(at * player.fps + 1e-8))
      }
    } else {
      lastReview.delete(store)
    }
    close()
  }
  const videoTakes = (takes ?? []).filter((take) => take.file.field === "video")
  const audible = audio ?? (videoTakes[0] ? candidateKey(videoTakes[0]) : "")
  const ends = videoTakes.map((take) => endOf(take.file, measured[candidateKey(take)]) ?? 0)
  const common = ends.length ? Math.min(...ends) : 0
  const longest = Math.max(0, ...ends)
  const ready = common > 0 && videoTakes.every((take) => measured[candidateKey(take)] > 0)
  const fps = videoTakes[0]?.file.fps
  useEffect(() => {
    if (!ready && playing) seek(time.get())
  }, [ready, playing, seek, time])
  const remaining = useMemo(() => all.filter((take) => !pins.some((pin) => candidateKey(take) === candidateKey(pin))), [all, pins])
  const options = useMemo(() => remaining.map((take) => <option key={candidateKey(take)} value={candidateKey(take)}>{take.label}</option>), [remaining])
  const onSourceReady = useCallback((key: string, duration: number) => {
    setMeasured((was) => (was[key] === duration ? was : { ...was, [key]: duration }))
  }, [])
  const change = (next: Candidate[]) => {
    seek(time.get())
    setPins(next.map(({ id, sha256 }) => ({ id, sha256 })))
    if (!next.some((take) => candidateKey(take) === single)) setSingle("")
    if (audio && !next.some((take) => candidateKey(take) === audio)) setAudio(null)
    setMeasured((was) => Object.fromEntries(next.filter((t) => was[candidateKey(t)]).map((t) => [candidateKey(t), was[candidateKey(t)]])))
    setCopiedLink(false)
  }
  const target = (event: PointerEvent<HTMLDivElement>) => {
    if (zoom === 1) return
    const bounds = event.currentTarget.getBoundingClientRect()
    const part = (value: number) => Math.min(100, Math.max(0, value * 100))
    setCenter(`${part((event.clientX - bounds.left) / bounds.width)}% ${part((event.clientY - bounds.top) / bounds.height)}%`)
  }
  const style = useMemo(() => ({ transform: `scale(${zoom})`, transformOrigin: center }), [zoom, center])
  return <div role="dialog" ref={dialog} tabIndex={-1} className="compare-takes canvas-control" aria-label="Compare takes"
    onKeyDown={(event) => {
      // Keep canvas approval, render and undo shortcuts out of a read-only review.
      event.stopPropagation()
      if (event.key === "Escape") { event.preventDefault(); finish(); return }
      if (!fps || !ready || event.target instanceof HTMLSelectElement || event.target instanceof HTMLInputElement) return
      if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
        event.preventDefault()
        seek(Math.min(longest, stepTime(time.get(), fps, event.key === "ArrowLeft" ? -1 : 1)))
      }
    }}>
    <div className="compare-bar">
      <h2>Compare takes</h2>
      {takes && initial && <>
        {pins.length < 3 && <select aria-label="Add take" value="" disabled={!remaining.length} onChange={(event) => {
          const added = remaining.find((take) => candidateKey(take) === event.target.value)
          if (added) change([...takes, added])
        }}>
          <option value="" disabled>{remaining.length ? "+ Add take" : "No other local takes"}</option>
          {options}
        </select>}
        <button type="button" className="tb" aria-pressed={!single} onClick={() => setSingle("")}>Split</button>
        {takes.map((take) => {
          const key = candidateKey(take)
          return <button type="button" key={key} className="tb compare-single" aria-pressed={single === key}
            aria-label={`Show ${take.label} alone`} onClick={() => setSingle(key)}>{take.label}</button>
        })}
        <select aria-label="Linked zoom" value={zoom} onChange={(event) => { setZoom(Number(event.target.value)); setCenter("50% 50%") }}>
          <option value="1">Fit</option>
          {[2, 4, 8].map((n) => <option key={n} value={n}>{n}×</option>)}
        </select>
        <button type="button" className="tb" onClick={() => {
          const at = time.get()
          seek(at)
          const url = `${location.origin}${to()}?${comparisonQuery({ pins, times: initial.times, at })}`
          if (navigator.clipboard?.writeText) {
            void navigator.clipboard.writeText(url).then(
              () => {
                setCopiedLink(true)
                setTimeout(() => setCopiedLink(false), 1600)
              },
              () => here(url),
            )
          } else {
            here(url)
          }
        }}>{copiedLink ? "Copied" : "Copy link"}</button>
      </>}
      <button type="button" className="tb compare-close" aria-label="Close comparison" onClick={finish}>Done<Icon name="close" /></button>
    </div>
    {!takes || !initial ? <p role="alert">This comparison needs the original local takes. One is missing or the link is invalid.</p> : <>
      <div className="compare-stage">
        {takes.map((take, index) => {
          const key = candidateKey(take)
          const file = take.file
          const end = endOf(file, measured[key])
          return <figure key={key} hidden={Boolean(single && single !== key)} data-take={take.label}>
            <figcaption>
              <strong>{take.label}</strong>
              {take.approved && <span>Approved</span>}
              {index > 0 && <button type="button" className="iconb" aria-label={`Remove ${take.label} from comparison`}
                onClick={() => change(takes.filter((item) => item !== take))}><Icon name="close" /></button>}
            </figcaption>
            <div className="compare-picture" data-zoomed={zoom > 1 || undefined}
              onPointerDown={(event) => { if (zoom > 1) { event.currentTarget.setPointerCapture(event.pointerId); target(event) } }}
              onPointerMove={(event) => { if (event.currentTarget.hasPointerCapture(event.pointerId)) target(event) }}>
              <TakeMedia take={take} project={project} style={style} videos={videos} time={time}
                muted={audible !== key} end={end} onReady={onSourceReady} />
            </div>
            <div className="compare-facts">
              {file.width && file.height && <span>{file.width} × {file.height}</span>}
              {file.fps && <span>{Number(file.fps.toFixed(3))} fps</span>}
              {end && <span>{end.toFixed(2)} s</span>}
              <TakeFrame file={file} time={time} />
              {take.elapsed && <span>Made in {(take.elapsed / 1000).toFixed(1)} s</span>}
            </div>
          </figure>
        })}
      </div>
      {zoom > 1 && <span>Click or drag on a picture to move the zoom on every take.</span>}
      {playback.error && <span role="alert">{playback.error}</span>}
      {videoTakes.length > 0 && <div className="compare-bar">
        <button type="button" className="tb primary" disabled={!ready} onClick={() => { setCopiedLink(false); playback.toggle(common) }}>{playing ? "Pause" : "Play"}</button>
        <CompareScrubber time={time} fps={fps ?? undefined} ready={ready} longest={longest} seek={seek} />
        <span>Loop {common.toFixed(2)} s</span>
        <label>Audio <select aria-label="Audio" value={audible} onChange={(event) => setAudio(event.target.value)}>
          <option value="">Muted</option>
          {videoTakes.map((take) => <option value={candidateKey(take)} key={candidateKey(take)}>{take.label}</option>)}
        </select></label>
      </div>}
      {initial.times.length > 0 && <CompareMarks times={initial.times} time={time} seek={seek} />}
    </>}
  </div>
}

function TakeMedia({ take, project, style, videos, time, muted, end, onReady }: {
  take: Candidate; project: string; style: CSSProperties; videos: RefObject<Map<string, HTMLVideoElement>>
  time: Signal<number>; muted: boolean; end: number | undefined; onReady(id: string, duration: number): void
}) {
  const gap = useSyncExternalStore(time.subscribe, () => end !== undefined && time.get() >= end)
  return <>
    <Source take={take} project={project} style={style} videos={videos} time={time} muted={muted} gap={gap} onReady={onReady} />
    {gap && end !== undefined && <span>Gap · ends at {end.toFixed(3)} s</span>}
  </>
}

function TakeFrame({ file, time }: { file: Candidate["file"]; time: Signal<number> }) {
  const frame = useSyncExternalStore(time.subscribe, () => nominalFrame(file, time.get()))
  return frame !== undefined ? <span>Frame {frame}</span> : null
}

function CompareScrubber({ time, fps, ready, longest, seek }: {
  time: Signal<number>; fps: number | undefined; ready: boolean; longest: number; seek(at: number): void
}) {
  const at = useSignal(time)
  return <>
    {fps && <>
      <button type="button" className="tb" aria-label="Previous frame" disabled={!ready || at <= 0} onClick={() => seek(stepTime(at, fps, -1))}>−1</button>
      <button type="button" className="tb" aria-label="Next frame" disabled={!ready || stepTime(at, fps, 1) >= longest} onClick={() => seek(stepTime(at, fps, 1))}>+1</button>
    </>}
    <output aria-label="Time">{at.toFixed(2)} s</output>
    <input aria-label="Shared playhead" type="range" min={0} max={Math.max(longest, at)} step="any" value={at} disabled={!ready}
      onChange={(event) => seek(Number(event.target.value))} />
  </>
}

function CompareMarks({ times, time, seek }: { times: number[]; time: Signal<number>; seek(at: number): void }) {
  const current = useSignal(time)
  return <div className="compare-bar compare-marks">
    Marks
    {times.map((at, i) => <button type="button" className="tb" key={i} aria-pressed={current === at} onClick={() => seek(at)}>{at} s</button>)}
  </div>
}

const Source = memo(function Source({ take, project, style, videos, time, muted, gap, onReady }: {
  take: Candidate; project: string; style: CSSProperties; videos: RefObject<Map<string, HTMLVideoElement>>
  time: Signal<number>; muted: boolean; gap: boolean; onReady(id: string, duration: number): void
}) {
  const { client } = useConnection()
  const video = useRef<HTMLVideoElement>(null)
  const [image, setImage] = useState<string>()
  const [failed, setFailed] = useState(false)
  const path = client.file(project, take.file.path)
  const id = candidateKey(take)
  useEffect(() => {
    const player = video.current
    let live = true
    let release: (() => void) | undefined
    if (player) {
      videos.current.set(id, player)
      player.volume = playerVolume.get() || 1
      void client.transport.media(path).then((media) => {
        if (!live) return media.release()
        release = () => media.release()
        media.show(player)
      }).catch(() => { if (live) setFailed(true) })
    } else {
      void client.transport.src(path).then((url) => {
        if (url.startsWith("blob:")) release = () => URL.revokeObjectURL(url)
        if (live) setImage(url)
        else release?.()
      }).catch(() => { if (live) setFailed(true) })
    }
    return () => {
      live = false
      videos.current.delete(id)
      release?.()
    }
  }, [client, videos, id, path])
  if (failed) return <span role="alert">Could not display {take.label} in this browser.</span>
  if (take.file.field === "image") return image ? <img style={style} src={image} alt={take.label} draggable={false} onError={() => setFailed(true)} /> : null
  return <video ref={video} style={style} aria-label={take.label} playsInline muted={muted} hidden={gap} preload="auto"
    onLoadedMetadata={(event) => {
      const el = event.currentTarget
      if (!Number.isFinite(el.duration) || el.duration <= 0) {
        setFailed(true)
        onReady(id, 0)
        return
      }
      el.currentTime = Math.min(el.duration, time.get())
      onReady(id, el.duration)
    }} onError={() => { setFailed(true); onReady(id, 0) }} />
})

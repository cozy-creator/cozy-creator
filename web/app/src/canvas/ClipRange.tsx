import { useRef } from "react"
import { Thumb } from "./Media"
import { timecode } from "./ranges"
import { useBoundedTrim } from "./timeline/trim"

const STRIP = 6

/** A video's frames as a strip, with its in and out dragged on it, a frame at a time. What's let go is written; the arrows move a frame. */
export function ClipRange({ sha256, frames, fps, from, to, width, label, onSet }: { sha256: string; frames: number; fps: number; from: number; to: number; width: number; label: string; onSet(from: number, to: number): void }) {
  const bar = useRef<HTMLDivElement>(null)
  const { range: now, handleProps } = useBoundedTrim({
    min: 0,
    max: frames,
    minSpan: 1,
    from,
    to,
    getRect: () => bar.current?.getBoundingClientRect(),
    onCommit: (next) => onSet(next.from, next.to),
  })
  const at = (frame: number) => `${(frame / Math.max(1, frames)) * 100}%`
  return (
    <div className="clip-range canvas-control" ref={bar} role="group" aria-label={label}>
      <Thumb sha256={sha256} cardWidth={width} strip={STRIP} className="clip-strip" />
      <span className="clip-out" style={{ left: 0, width: at(now.from) }} />
      <span className="clip-out" style={{ right: 0, width: `${((frames - now.to) / Math.max(1, frames)) * 100}%` }} />
      <span className="clip-handle canvas-control" role="slider" tabIndex={0} aria-label={`${label}: in`} aria-valuemin={0} aria-valuemax={frames} aria-valuenow={now.from} aria-valuetext={timecode(now.from, fps)} style={{ left: at(now.from) }} {...handleProps("from")} />
      <span className="clip-handle out canvas-control" role="slider" tabIndex={0} aria-label={`${label}: out`} aria-valuemin={0} aria-valuemax={frames} aria-valuenow={now.to} aria-valuetext={timecode(now.to, fps)} style={{ left: at(now.to) }} {...handleProps("to")} />
      <span className="clip-tc">
        {timecode(now.from, fps)}–{timecode(now.to, fps)}
      </span>
    </div>
  )
}

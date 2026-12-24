import { useLayoutEffect, useRef, useState } from "react"
import { useConnection } from "../../app/Connection"
import { Icon } from "../../ui/Icon"
import { useSignal } from "../../ui/signal"
import { useCanvasStore } from "../context"
import { Thumb } from "../media/Thumb"
import { FPS } from "../ranges"
import { Transport } from "../timeline/Player"
import { Preview } from "../timeline/Preview"
import type { animatic } from "./model"

/** A read-only snapshot. Reuse the Edit player's clock, file streaming and controls without
 * creating a cut or submitting any jobs. Unavailable pictures still have their planned time. */
export function Animatic({ plan, close }: { plan: ReturnType<typeof animatic>; close: () => void }) {
  const { client } = useConnection()
  const store = useCanvasStore()
  const [preview] = useState(() => new Preview(client, store.projectId))
  const holder = useRef<HTMLDivElement>(null)
  const still = useRef<HTMLCanvasElement>(null)
  const showing = useSignal(preview.showing) ?? 0
  const live = useSignal(preview.live)
  const ready = useSignal(preview.ready)
  const kept = useSignal(preview.kept)
  const failed = useSignal(preview.failed)
  const { shot, number, gap } = plan.captions[showing]
  const clip = plan.layout.placed[showing].clip
  const video = clip.field === "video"
  const held = video && kept && kept.path === clip.path && !live
  useLayoutEffect(() => {
    preview.attach(holder.current, still.current)
    preview.edit(plan.layout, FPS)
    preview.play()
    return () => preview.attach(null, null)
  }, [preview, plan])
  useLayoutEffect(() => {
    if (failed) preview.pause()
  }, [preview, failed])
  return (
    <div className="sb-preview" onKeyDown={event => {
      if (event.key === " " && !(event.target instanceof HTMLButtonElement)) {
        event.preventDefault()
        event.stopPropagation()
        preview.toggle()
      }
    }}>
      <div className="sb-bar">
        <button type="button" className="tb" onClick={close}><Icon name="back" /> Storyboard</button>
        <strong>Shot {number}</strong>
        <span>{shot.scene}</span>
      </div>
      <div className="sb-screen">
        <div className="tl-monitor" onClick={() => preview.toggle()}>
          {clip.sha256 && !failed && !(video && live && ready) && !held && <Thumb sha256={clip.sha256} cardWidth={1024} />}
          <canvas ref={still} className={held ? "" : "off"} />
          <div ref={holder} className={video && live && ready ? "tl-video" : "tl-video off"} />
          {(!clip.sha256 || failed) && <p className="tl-empty">{failed || gap || shot.notes || `Shot ${number}`}</p>}
        </div>
      </div>
      <div className="sb-caption">{(clip.sha256 || gap) && shot.notes}</div>
      <Transport playback={preview} frames={plan.layout.frames} fps={FPS} />
    </div>
  )
}

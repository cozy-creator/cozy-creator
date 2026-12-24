import { useEffect, useLayoutEffect, useRef, useState } from "react"
import type { HeldMedia } from "../../api/transport"
import { useConnection } from "../../app/Connection"
import { useCanvasStore } from "../context"
import type { Playhead } from "../mediaViewModel"
import type { GlimpseFrame } from "../state"
import type { VideoPlayback } from "../timeline/Player"

/** Where each run's glimpse last was, by its run and the revision it played: a newer revision of it starts there, however its box redrew. */
const glimpsedAt = new Map<string, { rev: number; at: number; playing: boolean }>()

/** Clears remembered glimpse playback positions for a closed/locked project. */
export function clearGlimpsedAt(project: string) {
  const prefix = `${project}\0`
  for (const key of glimpsedAt.keys()) if (key.startsWith(prefix)) glimpsedAt.delete(key)
}

/**
 * What a render has made so far, its newest revision here, over the box until its take lands, and kept dimmed when it fails. A video (a
 * shot's segments 1..k, joined) plays silent and looping at rest; opened, beside its beats or not, it waits with its controls, to play with
 * its sound and seek. A newer revision (1..k+1) loads where it was, playing on if it was.
 */
export function Glimpse({
  glimpse,
  failed,
  open,
  playhead,
  controller,
}: {
  glimpse: GlimpseFrame
  failed: boolean
  open: boolean
  playhead: { current: Playhead | null }
  controller?: VideoPlayback
}) {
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
    if (!store.projectId) {
      setSrc(undefined)
      return
    }
    let live = true
    const path = client.output({ project: store.projectId, run: glimpse.run }, glimpse.output, glimpse.index, glimpse.rev)
    void (
      glimpse.media === "video"
        ? client.transport.media(path)
        : client.transport.src(path).then((url) => ({ url, show() {}, release() {} }))
    ).then(
      (one) => {
        if (!live) return one.release()
        // Where it is now, else where it last was: its element redrawn, or a revision before still on its way.
        const el = element.current
        const was = glimpsedAt.get(key)
        resume.current =
          el?.currentSrc && !resume.current
            ? { at: el.currentTime, playing: !el.paused }
            : was && was.rev < glimpse.rev
              ? { at: was.at, playing: was.playing }
              : resume.current
        playing.current = glimpse.rev
        setHeld(one)
        setSrc(one.url)
      },
      () => {},
    )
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
    if (el.readyState >= 1 && !resume.current) {
      glimpsedAt.set(key, { rev: playing.current, at: el.currentTime, playing: !el.paused })
    }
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
            onClick={
              open && controller
                ? (event) => {
                    event.stopPropagation()
                    controller.toggle()
                  }
                : undefined
            }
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

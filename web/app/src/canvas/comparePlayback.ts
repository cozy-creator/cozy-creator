import { useCallback, useEffect, useRef, useState } from "react"
import { signal, type Signal } from "../ui/signal"

/** All decoders stay mounted across layout and sound changes. The first video supplies
 * source time while playing. Every pause or seek lands all sources at one timestamp. */
export function useComparisonPlayback(initial: number) {
  const videos = useRef(new Map<string, HTMLVideoElement>())
  const generation = useRef(0)
  const raf = useRef(0)
  const timeRef = useRef<Signal<number> | null>(null)
  if (!timeRef.current) timeRef.current = signal(initial)
  const time = timeRef.current
  const [playing, setPlaying] = useState(false)
  const [error, setError] = useState("")
  useEffect(() => () => {
    generation.current++
    cancelAnimationFrame(raf.current)
  }, [])

  const seek = useCallback((at: number) => {
    generation.current++
    cancelAnimationFrame(raf.current)
    for (const video of videos.current.values()) {
      video.pause()
      if (video.readyState >= 1) video.currentTime = Math.min(at, video.duration)
    }
    setPlaying(false)
    time.set(at)
  }, [time])

  function toggle(end: number) {
    const players = [...videos.current.values()]
    const clock = players[0]
    if (!clock || !end) return
    if (playing) return seek(clock.currentTime)
    const stamp = ++generation.current
    setError("")
    setPlaying(true)
    const start = (at: number) => {
      const playing = players.map((video) => {
        video.currentTime = at
        return video.play()
      })
      void Promise.all(playing).catch(() => {
        if (generation.current !== stamp) return
        seek(at)
        setError("Playback stopped. Check that this browser can play each file.")
      })
    }
    const tick = () => {
      if (generation.current !== stamp) return
      if (players.some((video) => video.ended) || clock.currentTime >= end) {
        time.set(0)
        start(0)
      } else {
        const at = clock.currentTime
        for (const video of players.slice(1)) {
          if (!video.seeking && Math.abs(video.currentTime - at) > 0.035) video.currentTime = at
        }
        time.set(at)
      }
      raf.current = requestAnimationFrame(tick)
    }
    const now = time.get()
    start(now >= end ? 0 : now)
    raf.current = requestAnimationFrame(tick)
  }

  return { videos, time, seek, playing, toggle, error }
}

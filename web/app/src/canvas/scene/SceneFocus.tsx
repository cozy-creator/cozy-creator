import { useEffect, useMemo, useRef, useState } from "react"
import type { SceneFilm, SceneShot } from "../../api/calcifer"
import { useConnection } from "../../app/Connection"
import { useAskedImage } from "../../app/media"
import { Icon } from "../../ui/Icon"
import { useCanvasStore } from "../context"
import { valueIn } from "../shown"
import type { NodeRecord } from "../state"
import { Plan } from "./Plan"
import { clock, momentAt, storyAt } from "./play"
import "./SceneFocus.css"

/** A Scene opened: its grey film plays, with everybody's name, the plan from above beside it, and its shots below (cl-1959). */
export function SceneFocus({ name, view }: { name: string; view: NodeRecord }) {
  const { client } = useConnection()
  const store = useCanvasStore()
  const project = store.projectId
  // The assistant may change it while it's open.
  const written = JSON.stringify(valueIn(view, "scene") ?? null)
  const [film, setFilm] = useState<SceneFilm>()
  const [failed, setFailed] = useState("")
  useEffect(() => {
    if (!project) return
    const asked = new AbortController()
    client.sceneFilm(project, name, asked.signal).then(
      (film) => { setFilm(film); setFailed("") },
      (error) => { if (!asked.signal.aborted) setFailed(error instanceof Error ? error.message : "The Scene couldn't be read.") },
    )
    return () => asked.abort()
  }, [client, project, name, written])
  if (!film) return failed ? <p className="muted scene-none">{failed}</p> : null
  if (!film.shots.length) return <p className="muted scene-none">It has no shot yet.</p>
  return <Film name={name} film={film} project={project!} />
}

function Film({ name, film, project }: { name: string; film: SceneFilm; project: string }) {
  const { client } = useConnection()
  const video = useRef<HTMLVideoElement>(null)
  const [chosen, setChosen] = useState(0)
  const [t, setT] = useState(0)
  const [playing, setPlaying] = useState(false)
  const at = Math.min(chosen, film.shots.length - 1)
  const shot = film.shots[at]
  const begins = useMemo(() => film.shots.reduce<number[]>((all, one) => [...all, all[all.length - 1] + one.seconds], [0]), [film])
  const clipOf = (i: number) => (film.shots[i]?.filmed ? client.sceneFile(project, name, i + 1, "mp4", film.rev) : undefined)
  const clip = useAskedImage(project, `${film.rev}-${at}`, clipOf(at))
  // A clip begins with its first picture, and a jump may be to its middle: names stand over it once it's there.
  const [arrived, setArrived] = useState<string>()
  const there = Boolean(clip.src) && arrived === clip.src
  const still = useAskedImage(project, `${film.rev}-${at}-still`, there || !shot.filmed ? undefined : client.sceneFile(project, name, at + 1, "png", film.rev))
  // The next one is there by the time it's played.
  useAskedImage(project, `${film.rev}-${at + 1}`, clip.src ? clipOf(at + 1) : undefined)
  const go = (i: number, from = 0) => { setChosen(i); setT(from); if (video.current && i === at) video.current.currentTime = from }

  // A clip goes on for up to 16 frames after its shot's end: there the next one begins.
  useEffect(() => {
    if (!playing) return
    let frame = 0
    const run = () => {
      const now = video.current?.currentTime ?? 0
      if (now >= shot.seconds - 0.01 || !shot.filmed) {
        if (at + 1 < film.shots.length) return go(at + 1)
        setPlaying(false)
        video.current?.pause()
        return setT(shot.seconds)
      }
      setT(Math.min(now, shot.seconds))
      frame = requestAnimationFrame(run)
    }
    frame = requestAnimationFrame(run)
    return () => cancelAnimationFrame(frame)
  }, [playing, at, shot, film, clip.src])
  useEffect(() => {
    const element = video.current
    if (!element || !clip.src) return
    if (playing) void element.play().catch(() => setPlaying(false))
    else element.pause()
  }, [playing, clip.src])
  const toggle = () => {
    if (!playing && at + 1 === film.shots.length && t >= shot.seconds - 0.05) go(0)
    setPlaying(!playing)
  }
  const moment = momentAt(shot, t)
  const story = storyAt(shot, t)
  return (
    <div className="scene-focus" onKeyDown={(event) => { if (event.key === " " && !(event.target as Element).closest("button")) { event.preventDefault(); toggle() } }} tabIndex={-1}>
      <div className="scene-view">
        {clip.src && <video key={clip.src} ref={video} src={clip.src} muted playsInline preload="auto" onError={clip.onError} onSeeked={() => setArrived(clip.src)}
          onLoadedData={(event) => { clip.onLoad(); if (t > 0.05) event.currentTarget.currentTime = t; else setArrived(clip.src) }} />}
        {!shot.filmed && <p className="muted scene-none">Nobody and nothing that it's to show is there.</p>}
        {still.src && <img src={still.src} alt="" draggable={false} onLoad={still.onLoad} onError={still.onError} />}
        {clip.failed && <p className="muted scene-none">This shot couldn't be drawn.</p>}
        {there && moment?.people.map((person) => person.head && (
          <span key={person.name} className="scene-tag" style={{ left: `${person.head[0] * 100}%`, top: `${Math.max(5, person.head[1] * 100)}%`, background: film.people[person.name] }}>{person.name}</span>
        ))}
        {story && <p className="scene-story"><span>{story}</span></p>}
      </div>
      <Plan shot={shot} moment={moment} colours={film.people} />
      <div className="scene-film">
        <div className="scene-top">
          <button type="button" className="tb scene-play" aria-label={playing ? "Pause" : "Play"} title={playing ? "Pause (Space)" : "Play (Space)"} onClick={toggle}><Icon name={playing ? "pause" : "play"} /></button>
          <span aria-label="Playhead">{clock(begins[at] + t)} / {clock(begins[film.shots.length])}</span>
        </div>
        <div className="scene-lane">
          {film.shots.map((one, i) => (
            <Strip key={`${i}-${one.name}`} shot={one} on={i === at} at={i === at ? t / one.seconds : undefined} project={project} sign={`${film.rev}-${i}-still`}
              path={one.filmed ? client.sceneFile(project, name, i + 1, "png", film.rev) : undefined} go={(share) => go(i, share * one.seconds)} />
          ))}
        </div>
      </div>
    </div>
  )
}

/** One shot, as wide as it's long: clicked, the film goes there. */
function Strip({ shot, on, at, project, sign, path, go }: { shot: SceneShot; on: boolean; at?: number; project: string; sign: string; path?: string; go(share: number): void }) {
  const still = useAskedImage(project, sign, path)
  return (
    <button type="button" className="scene-shot" data-goes-on={shot.goes_on || undefined} aria-current={on || undefined} title={shot.name} style={{ flexGrow: shot.seconds }}
      onClick={(event) => {
        const box = event.currentTarget.getBoundingClientRect()
        // From the keyboard it has no place: the shot's beginning.
        go(event.detail ? Math.min(0.98, Math.max(0, (event.clientX - box.left) / box.width)) : 0)
      }}>
      {still.src && <img src={still.src} alt="" draggable={false} onLoad={still.onLoad} onError={still.onError} />}
      <span className="scene-shot-name">{shot.name}</span>
      <span className="scene-shot-long">{shot.seconds} s</span>
      {at !== undefined && <i className="scene-now" style={{ left: `${at * 100}%` }} />}
    </button>
  )
}

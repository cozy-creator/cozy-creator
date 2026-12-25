import { useLayoutEffect, useRef, useState } from "react"
import { type Asking, asking } from "../api/thumbs"
import { useConnection } from "../app/Connection"
import { useCanvasStore } from "./context"
import type { CropRect } from "./cropMath"
import { cutStyle, onlyHere } from "./pageFiles"

/** The take shown and at most four neighbours, each its own file, decoded. */
const HELD = 5

interface Source {
  key: string
  sha: string
  /** What it's drawn from: a file this page has itself, */
  here?: string
  /** or its own file, project-relative; none, the thumbnail Calcifer keeps of `file` (cl-982). */
  path?: string
  file: string
  /** Only this much of it. */
  rect?: CropRect
}

interface Picture extends Source {
  image: HTMLImageElement
  ready: boolean
  dead: boolean
  running: boolean
  /** Asked for again only when its `asking` says. */
  waiting: boolean
  /** Unavailable, until its file's next event. */
  gone: boolean
  /** Each ask's number: an answer to an earlier one is let go. */
  tries: number
  asked?: Asking
  request?: AbortController
  /** Its bytes in this page's memory: the image's source. */
  url?: string
}

interface Buffer {
  pictures: Map<string, Picture>
  sources: Map<string, Source>
  queue: Picture[]
  selected: string
  /** The selected take's thumbnail, drawn until its own file is decoded: none when it has no file of its own to draw. */
  standIn: string
  wanted: string[]
  displayed: Picture | null
  stopped: boolean
}

export interface BufferedImageProps {
  /** The picture shown, or none. While it loads, the picture shown before it stays; no other take's ever stands in for it (cl-942). */
  sha256: string | null
  /** Nearby versions, nearest first, kept decoded. The current image and at most four neighbors are held. */
  neighbors: string[]
  /** The shown take's own file, project-relative: what's drawn, never a copy of it. */
  originalPath?: string
  neighborPaths?: Record<string, string>
  onSize(aspect: number, pixels: { width: number; height: number }): void
}

const from = (source: Omit<Source, "key">) => source.here ?? source.path ?? source.file
const keyed = (source: Omit<Source, "key">): Source => ({ ...source, key: JSON.stringify([from(source), source.rect ?? null]) })

/** `image` drawn whole, or so that only `rect` of it fills its place. */
function cutTo(image: HTMLImageElement, rect?: CropRect) {
  image.removeAttribute("style")
  if (rect) Object.assign(image.style, cutStyle(rect))
}

/** A picture in Focus (cl-1184; Paul, 11-17: "displaying full resolution right?"): its own file at its own pixels, never a thumbnail's
 *  copy (its frame draws them as they are past 1:1). Its thumbnail shows at once, until the file is decoded. Its neighbouring takes'
 *  files stay decoded, so a step to one swaps at once. */
export function BufferedImage({ sha256, neighbors, originalPath, neighborPaths, onSize }: BufferedImageProps) {
  const { client, bridge, privateViewEpoch, signedOut } = useConnection()
  const store = useCanvasStore()
  const project = store.projectId
  const host = useRef<HTMLSpanElement>(null)
  const held = useRef<Buffer | null>(null)
  const sized = useRef(onSize)
  sized.current = onSize
  const [failed, setFailed] = useState(false)
  // Its own picture drawn: until then its frame pulses, faintly (cl-982).
  const [shown, setShown] = useState(false)
  const sources = [...new Set([...(sha256 ? [sha256] : []), ...neighbors])].slice(0, HELD).flatMap((sha): Source[] => {
    const held = store.files.get(sha)
    const file = held?.of?.sha256 ?? sha
    const here = held?.of ? store.files.get(file)?.picture : held?.picture
    if (!here && onlyHere(file)) return []
    const path = held?.of?.path ?? (sha === sha256 ? originalPath : undefined) ?? neighborPaths?.[sha]
    return [keyed({ sha, here: here ?? undefined, path, file, rect: held?.rect })]
  })
  const own = sources[0]?.sha === sha256 ? sources[0] : undefined
  const selected = own?.key ?? ""
  const standIn = own && (own.here || own.path) && !onlyHere(own.file) ? keyed({ sha: own.sha, file: own.file, rect: own.rect }) : null
  const all = standIn ? [sources[0], standIn, ...sources.slice(1)] : sources
  const wanted = all.map((source) => source.key)
  const windowKey = JSON.stringify(wanted)

  const discard = (buffer: Buffer, picture: Picture) => {
    picture.dead = true
    picture.running = false
    picture.request?.abort()
    picture.asked?.stop()
    picture.image.removeAttribute("src")
    if (picture.url) URL.revokeObjectURL(picture.url)
    picture.image.remove()
    buffer.pictures.delete(picture.key)
  }

  /** Nothing drawn: what it shows now can't be drawn, and no other picture is drawn in its place. */
  const hide = (buffer: Buffer) => {
    buffer.displayed = null
    setShown(false)
    host.current?.replaceChildren()
    host.current?.removeAttribute("data-displayed-sha")
    host.current?.removeAttribute("data-displayed-resolution")
    host.current?.removeAttribute("data-displayed-width")
  }

  const reveal = (buffer: Buffer, picture: Picture) => {
    const element = host.current
    if (!element || buffer.stopped || picture.dead || !picture.ready) return
    // The selected take's own file; until that's drawn, its thumbnail.
    if (picture.key !== buffer.selected && (picture.key !== buffer.standIn || buffer.displayed?.key === buffer.selected)) return
    element.dataset.displayedSha = picture.sha
    if (buffer.displayed === picture && picture.image.parentElement === element) return
    // Reuse the decoded element itself; changing a React img key or src could paint a blank frame.
    element.replaceChildren(picture.image)
    element.dataset.displayedResolution = picture.here || picture.path ? "original" : "thumbnail"
    element.dataset.displayedWidth = String(picture.image.naturalWidth)
    buffer.displayed = picture
    setFailed(false)
    setShown(true)
    const { naturalWidth: width, naturalHeight: height } = picture.image
    const { w, h } = picture.rect ?? { w: 1, h: 1 }
    const size = { width: width * w, height: height * h }
    if (width && height) sized.current(size.width / size.height, size)
  }

  /** `picture` asked for, at once, from its project's store, as every file is (`asking`): its thumbnail fetched into this page's memory, so
   *  a `202` (not made yet) is seen; its own file from its URL. */
  const load = (buffer: Buffer, picture: Picture) => {
    const id = project
    if (!id || buffer.stopped || picture.dead || picture.ready || picture.running || picture.waiting) return
    const path = picture.path ? client.file(id, picture.path) : client.thumb(id, picture.file)
    if (!picture.asked && !picture.here) {
      // Its first ask goes through its asking, as every viewer's does: one another viewer gave up on says so at once.
      picture.waiting = true
      picture.asked = asking(id, picture.file, path, () => {
        picture.waiting = false
        queueMicrotask(() => {
          if (!buffer.stopped && !picture.dead && store.active && store.projectId === id && buffer.pictures.get(picture.key) === picture) refresh(buffer)
        })
      }, () => {
        picture.gone = true
        if (buffer.selected !== picture.key) return
        if (buffer.displayed?.sha !== picture.sha) hide(buffer)
        setFailed(true)
      })
      picture.asked.start()
      return
    }
    const asked = picture.asked!
    picture.running = true
    const attempt = ++picture.tries
    const current = () => !buffer.stopped && !picture.dead && store.active && store.projectId === id
      && buffer.pictures.get(picture.key) === picture && picture.tries === attempt
    const wait = (tell: () => void) => {
      picture.running = false
      picture.waiting = true
      tell()
    }
    void (async () => {
      // A box's first picture asked once the frame it's drawn in is up: fifty requests set up at once held a project's first frame
      // ~100 ms (web-opens A/B 43395065723).
      if (!buffer.displayed && attempt === 1) await new Promise((done) => requestAnimationFrame(() => setTimeout(done, 0)))
      if (!current()) return
      let src: string
      if (picture.here) src = picture.here
      else if (picture.path) {
        // Its own file is never a 202: drawn from its URL, as it is, with no copy of its bytes in this page.
        src = await client.transport.src(path)
        if (!current()) {
          if (src.startsWith("blob:")) URL.revokeObjectURL(src)
          return
        }
        if (src.startsWith("blob:")) {
          if (picture.url) URL.revokeObjectURL(picture.url)
          picture.url = src
        }
      } else {
        const request = (picture.request = new AbortController())
        const response = await client.transport.fetch(path, { signal: request.signal })
        if (!current()) { void response.body?.cancel(); return }
        if (response.status === 202 || !response.ok) {
          void response.body?.cancel()
          return wait(response.status === 202 ? asked.pending : asked.failed)
        }
        const blob = await response.blob()
        if (!current()) return
        if (picture.url) URL.revokeObjectURL(picture.url)
        src = picture.url = URL.createObjectURL(blob)
      }
      picture.image.src = src
      await picture.image.decode()
      if (!current()) return
      picture.running = false
      picture.ready = true
      picture.gone = false
      picture.asked?.shown()
      reveal(buffer, picture)
      refresh(buffer)
    })().catch((error) => {
      if (!current()) return
      if (picture.here) return store.lostFile(picture.sha)
      wait(error instanceof DOMException && error.name === "AbortError" ? asked.held : asked.failed)
    })
  }

  /** The picture shown first, its thumbnail beside it, drawn as it comes; its neighbours once its own file is drawn. */
  const pump = (buffer: Buffer) => {
    if (!project || buffer.stopped) return
    buffer.queue = buffer.queue.filter((picture) => !picture.dead && !picture.ready)
    const selected = buffer.pictures.get(buffer.selected)
    if (selected && !selected.ready) {
      const standIn = buffer.pictures.get(buffer.standIn)
      if (standIn) load(buffer, standIn)
      load(buffer, selected)
    } else for (const picture of buffer.queue) load(buffer, picture)
  }

  const refresh = (buffer: Buffer) => {
    if (buffer.stopped) return
    const selected = buffer.pictures.get(buffer.selected)
    const standIn = buffer.pictures.get(buffer.standIn)
    if (selected?.ready) reveal(buffer, selected)
    // A cut picture is its next file's own pixels, and one drawn from this page's file its own: no thumbnail stands in for either meanwhile.
    else if (standIn?.ready && buffer.displayed?.sha !== standIn.sha && (!buffer.displayed?.rect || standIn.rect)) reveal(buffer, standIn)
    if (selected && !selected.ready && selected.gone) {
      if (buffer.displayed?.sha !== selected.sha) hide(buffer)
      setFailed(true)
    }
    const keep = new Set(buffer.wanted)
    // Its own file drawn, its thumbnail goes.
    if (selected?.ready) keep.delete(buffer.standIn)
    const most = HELD + Number(keep.has(buffer.standIn))
    // A far jump keeps the previous picture while loading without growing the decoded-image budget.
    if (buffer.displayed && !keep.has(buffer.displayed.key)) {
      keep.add(buffer.displayed.key)
      for (let i = buffer.wanted.length - 1; keep.size > most && i >= 0; i--) {
        if (buffer.wanted[i] !== buffer.selected && buffer.wanted[i] !== buffer.standIn) keep.delete(buffer.wanted[i])
      }
    }
    for (const picture of buffer.pictures.values()) if (!keep.has(picture.key)) discard(buffer, picture)
    for (const key of keep) {
      const held = buffer.pictures.get(key)
      if (held) {
        if (!held.ready && !held.running && !buffer.queue.includes(held)) buffer.queue.push(held)
        continue
      }
      const source = buffer.sources.get(key)
      if (!source) continue
      if (key === buffer.standIn && buffer.pictures.get(buffer.selected)?.ready) continue
      // The same picture decoded here, only cut otherwise: its element is taken over, so it's drawn in this very frame.
      const same = (key === buffer.selected || key === buffer.standIn)
        && [...buffer.pictures.values()].find((picture) => picture.ready && from(picture) === from(source))
      if (same) {
        buffer.pictures.delete(same.key)
        cutTo(same.image, source.rect)
        const picture: Picture = { ...same, ...source }
        buffer.pictures.set(key, picture)
        reveal(buffer, picture)
        continue
      }
      const image = new Image()
      image.alt = ""
      image.draggable = false
      image.decoding = "async"
      cutTo(image, source.rect)
      const picture: Picture = { ...source, image, ready: false, dead: false, running: false, waiting: false, gone: false, tries: 0 }
      buffer.pictures.set(key, picture)
      buffer.queue.push(picture)
    }
    buffer.queue = buffer.queue.filter((picture) => !picture.dead)
    buffer.queue.sort((a, b) => Number(b.key === buffer.selected) - Number(a.key === buffer.selected))
    pump(buffer)
  }

  useLayoutEffect(() => {
    const buffer: Buffer = { pictures: new Map(), sources: new Map(), queue: [], selected, standIn: "", wanted: [], displayed: null, stopped: false }
    held.current = buffer
    setFailed(false)
    const stop = () => {
      buffer.stopped = true
      for (const picture of buffer.pictures.values()) discard(buffer, picture)
      buffer.queue = []
      buffer.sources.clear()
      buffer.selected = ""
      buffer.standIn = ""
      buffer.wanted = []
      hide(buffer)
    }
    const epoch = project ? bridge.projectEpoch(project) : 0
    const unwatch = privateViewEpoch.subscribe(() => {
      if (project && bridge.projectEpoch(project) !== epoch) stop()
    })
    const unsign = signedOut.subscribe(() => { if (signedOut.get()) stop() })
    if (!project || signedOut.get()) stop()
    return () => {
      unwatch()
      unsign()
      stop()
    }
  }, [client, bridge, privateViewEpoch, signedOut, store, project])

  useLayoutEffect(() => {
    const buffer = held.current
    if (!buffer || buffer.stopped) return
    buffer.selected = selected
    buffer.standIn = standIn?.key ?? ""
    buffer.wanted = wanted
    buffer.sources = new Map(all.map((source) => [source.key, source]))
    // Saved, a file goes by its hash, and is drawn as it was.
    for (const source of all) Object.assign(buffer.pictures.get(source.key) ?? {}, { sha: source.sha })
    setFailed(false)
    // Showing none, as while a take is made or its file is on its way here: the picture before it goes, so it can't be taken for it.
    if (!selected) hide(buffer)
    refresh(buffer)
  }, [client, store, project, selected, windowKey, sha256])

  return <>
    <span ref={host} className="buffered-image" data-loading={sha256 && !shown && !failed ? "" : undefined} style={{ position: "absolute", inset: 0, display: "block", pointerEvents: "none" }} />
    {failed && <span className="media-note">This image isn't available</span>}
  </>
}

import { useQuery } from "@tanstack/react-query"
import { type CSSProperties, useEffect, useLayoutEffect, useRef, useState } from "react"
import { type LatentWatch, watchLatent } from "../../api/latents"
import type { Run } from "../../api/calcifer"
import { runFullQuery, runQuery } from "../../api/queries"
import { useConnection } from "../../app/Connection"
import { mediaEpoch } from "../../app/media"
import { percentOf } from "../../panels/format"
import { textOf } from "../../panels/newrun/fields"
import { tabShown, useSignal } from "../../ui/signal"
import type { Ghost } from "../CanvasStore"
import { isFramed } from "../cardViewModel"
import { useCanvasStore } from "../context"
import { fieldsOf } from "../controls"
import { isEditMention, mentionRoleOf } from "../ranges"
import { sentPictures, valueIn, watched } from "../shown"
import type { NodeRecord } from "../state"
import { streamedWords } from "../streamed"
import { chipWords, mentionsIn, withMentions } from "../text"
import { UNSUPPORTED } from "../Unsupported"
import { isSelf } from "../versions"
import { Thumb } from "./Thumb"

/** How far it's got, in one line: an import placed, or an Edit rendered here. */
export interface Way {
  veil?: boolean
  fraction?: number
  phase?: string
  says?: string
  /** Numeric readout (e.g. "42%") kept whole beside `says`, never ellipsized. */
  count?: string
  rendering?: boolean
}

/** How far it's got, on the picture: a veil that moves and never reflows, and the one line it says. An Edit rendered here is a progress bar. */
export function Progress({ veil = true, fraction, says, count, phase, rendering }: Way) {
  const percent = fraction === undefined ? undefined : percentOf(fraction)
  return (
    <div
      className={`prog ${fraction === undefined ? "unknown" : ""} ${phase ?? ""}`}
      {...(rendering ? { role: "progressbar", "aria-label": "Rendering", "aria-valuenow": percent ?? 0 } : {})}
    >
      {veil && <i style={percent === undefined ? undefined : { transform: `translateX(${percent - 100}%)` }} />}
      {(says || count) && (
        <b>
          {says && <span className="prog-label">{says}</span>}
          {says && count ? " " : null}
          {count && <span className="prog-num">{count}</span>}
        </b>
      )}
    </div>
  )
}

/** What its run is making, faded under how far it's got (cr-282): the newest picture its machine made of the latents, watched while its run
 *  goes and this tab is seen (`watchLatent`, asked of Calcifer once for this and the board's card). The take replaces it. */
export function LatentPreview({ view, number }: { view: NodeRecord; number: number }) {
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
export const useWords = (view: NodeRecord, number: number | undefined): string | undefined => streamedWords(useWriting(view, number))

/** The run `number` that writes a box of words. */
export function useWriting(view: NodeRecord, number: number | undefined): Run | undefined {
  const { client } = useConnection()
  const store = useCanvasStore()
  const project = store.projectId
  const text = Boolean(view.asset?.tool && view.asset.kind === "text" && number !== undefined)
  const { data } = useQuery({ ...runQuery(client, project ?? "", number ?? 0), enabled: Boolean(project) && text })
  return text ? (data ?? (view.run?.number === number ? view.run : undefined)) : undefined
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

/** Words as a frame draws them, read only: each mention a chip, struck through when it names nothing or its tool can't use it, saying why. */
export function Said({ words, view, name }: { words: string; view: NodeRecord; name: string }) {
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

/** Use the actual files for a submitted run and Original references for a draft. */
export function Ghosts({ name, view, sent, cardWidth = 960 }: { name: string; view: NodeRecord; sent?: string[]; cardWidth?: number }) {
  const store = useCanvasStore()
  useSignal(store.names)
  useSignal(store.tools)
  const pictures: Ghost[] = sent?.map((sha256) => ({ mention: sha256, sha256 })) ?? (view.asset ? store.mentionedPictures(name) : [])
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
    <div
      ref={element}
      className={`ghosts ${frame ? "fixed-image-references" : ""}`}
      data-image-reference={view.asset?.kind === "image" ? "" : undefined}
      style={{ "--side": side, ...(frame ? { width: frame.width, height: frame.height } : {}) } as CSSProperties}
      aria-hidden
    >
      {pictures.map((ghost) =>
        ghost.sha256 ? (
          <Thumb key={ghost.mention} sha256={ghost.sha256} cardWidth={cardWidth / side} />
        ) : (
          <svg
            key={ghost.mention}
            className={`ghost-blank ${ghost.making ? "making" : ""}`}
            data-mention={ghost.mention}
            viewBox={`0 0 ${100 * (ghost.shape ?? 1)} 100`}
            preserveAspectRatio="xMidYMid meet"
          >
            <rect x="2" y="2" width={100 * (ghost.shape ?? 1) - 4} height="96" rx="3" />
          </svg>
        ),
      )}
    </div>
  )
}

/** A run's words can contain model-native labels. Only its structured references identify the files. */
function MadeFrom({ view, name, run, cardWidth }: { view: NodeRecord; name: string; run?: number; cardWidth: number }) {
  const { client } = useConnection()
  const store = useCanvasStore()
  const { data, isError } = useQuery({
    ...runFullQuery(client, store.projectId ?? "", run ?? 0, 0),
    enabled: Boolean(store.projectId && run !== undefined),
  })
  const sent = run !== undefined && !isError ? (sentPictures(data?.request?.input) ?? []) : undefined
  return <Ghosts name={name} view={view} sent={sent} cardWidth={cardWidth} />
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
                <Thumb
                  sha256={picture.sha256}
                  cardWidth={cardWidth / per}
                  onSize={(aspect) => setRead((was) => (was[picture.key] === aspect ? was : { ...was, [picture.key]: aspect }))}
                />
              ) : (
                <svg
                  className={`ghost-blank ${picture.making ? "making" : ""}`}
                  viewBox={`0 0 ${100 * (picture.shape ?? 1)} 100`}
                  preserveAspectRatio="xMidYMid meet"
                >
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
  const { data, isError } = useQuery({
    ...runFullQuery(client, store.projectId ?? "", run ?? 0, 0),
    enabled: Boolean(store.projectId && run !== undefined),
  })
  const control = view.asset && fieldsOf(view.asset, tools).find((held) => held.type === "prompt")
  if (!control) return null
  // In a picture's Focus it's the sheet it was as a draft: its words as they were typed, over the pale picture that's edited (cl-1927).
  const watch = view.ui.here && isFramed(view.asset) ? watched(view) : null
  const typed = watch?.id ? store.sentIn(name, watch.id, control.field) : undefined
  const own = typed ?? valueIn(view, control.field)
  const asked = run !== undefined && !isError && typed === undefined
  const words = asked ? textOf(data?.request?.input[control.field]) : typeof own === "string" ? own : null
  // The picture that's edited, by the words it was asked with. One asked elsewhere has only its run to tell.
  const edited = watch && !asked && typeof own === "string" ? mentionsIn(own).find(isEditMention) : undefined
  const pictures = watch && !asked
    ? [edited && store.fileOf(edited, name)?.sha256].filter((sha256): sha256 is string => Boolean(sha256))
    : asked
    ? (sentPictures(data?.request?.input) ?? [])
    : store.mentionedPictures(name).flatMap((ghost) => (ghost.sha256 ? [ghost.sha256] : []))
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
          {asked
            ? words
            : withMentions(words).map((part, i) => {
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

/** Dispatches the card's making backdrop layer (`making_media` full-bleed prompt/refs vs `made_from` reference ghosts). */
export function MakingBackdrop({
  kind,
  view,
  name,
  run,
  cardWidth,
}: {
  kind: "making_media" | "made_from"
  view: NodeRecord
  name: string
  run?: number
  cardWidth: number
}) {
  return kind === "making_media" ? (
    <Making view={view} name={name} run={run} cardWidth={cardWidth} />
  ) : (
    <MadeFrom view={view} name={name} run={run} cardWidth={cardWidth} />
  )
}

import { useQuery, useQueryClient } from "@tanstack/react-query"
import { useState } from "react"
import type { Leftover } from "../api/calcifer"
import { leftoversQuery } from "../api/queries"
import { useConnection } from "../app/Connection"
import { useAskedImage } from "../app/media"
import { Player } from "../canvas/Media"
import { say } from "../ui/notes"
import { Confirm, Failure, Section, useAsk } from "./common"
import { diskBytes, when } from "./format"

/** How many of them a first look shows. */
const FIRST = 6
const KINDS = { image: "Picture", video: "Video", audio: "Sound" } as const
const kindOf = (file: Leftover) => {
  const [kind] = file.media_type.split("/")
  return kind === "image" || kind === "video" || kind === "audio" ? kind : null
}
const files = (n: number) => (n === 1 ? "1 file" : `${n} files`)

/** One of them: its picture, a video's poster. A click shows it large, or plays it. */
function Tile({ id, file, large, onLarge }: { id: string; file: Leftover; large: boolean; onLarge: () => void }) {
  const { client } = useConnection()
  const kind = kindOf(file)
  const image = useAskedImage(id, file.sha256, kind === "image" || kind === "video" ? client.thumb(id, file.sha256) : undefined)
  const said = kind ? KINDS[kind] : "Data"
  const made = when(file.made_at_ms)
  const picture = image.src && <img key={image.request} src={image.src} alt="" draggable={false} onLoad={image.onLoad} onError={image.onError} />
  return (
    <li className={large ? "leftover large" : "leftover"}>
      {large && kind && kind !== "image" && <div className={`leftover-play ${kind}`}><Player field={kind} path={client.file(id, file.path)} auto /></div>}
      {!(large && kind !== "image") && (kind
        ? <button type="button" className="leftover-look" aria-expanded={large} aria-label={`${said}, ${made}`} onClick={onLarge}>{picture || said}</button>
        : <span className="leftover-look muted">No preview</span>)}
      <span className="leftover-said"><span>{said}</span><small>{diskBytes(file.bytes)}</small></span>
      <span className="leftover-said">
        <small className="muted">{made}</small>
        {large && kind !== "image" && <button type="button" className="more" onClick={onLarge}>Close</button>}
      </span>
    </li>
  )
}

/** Files that renders made here and no box uses any more (cl-1841): a look at each, and gone when their person says so. Only there when there are some. */
export function LeftoverFiles({ id }: { id: string }) {
  const { client } = useConnection()
  const queries = useQueryClient()
  const { data } = useQuery(leftoversQuery(client, id))
  const ask = useAsk()
  const [shown, setShown] = useState(false)
  const [all, setAll] = useState(false)
  const [large, setLarge] = useState<string>()
  if (!data?.files.length) return null
  const { files: left, bytes } = data
  const seen = all ? left : left.slice(0, FIRST)
  const remove = () => void ask.run(async () => {
    const gone = await client.deleteLeftovers(id, left.map((file) => file.sha256))
    await queries.invalidateQueries({ queryKey: ["project-leftovers", id] })
    const kept = left.length - gone.files.length
    say(`Deleted ${files(gone.files.length)} (${diskBytes(gone.bytes)}).${kept ? ` Cozy left ${files(kept)}, as they're in use or changed since.` : ""}`)
  })
  return (
    <Section title="Leftover files">
      <p>{files(left.length)} {left.length === 1 ? "takes" : "take"} up {diskBytes(bytes)}. Cozy made {left.length === 1 ? "it, and no box uses it" : "them, and no box uses them"} any more.</p>
      <div className="row">
        <button type="button" className="tb" aria-expanded={shown} onClick={() => setShown(!shown)}>{shown ? "Hide files" : "Show files"}</button>
      </div>
      {shown && (
        <>
          <ul className="leftovers">
            {seen.map((file) => (
              <Tile key={file.sha256} id={id} file={file} large={large === file.sha256} onLarge={() => setLarge(large === file.sha256 ? undefined : file.sha256)} />
            ))}
          </ul>
          {left.length > seen.length && <button type="button" className="tb" onClick={() => setAll(true)}>Show {left.length - seen.length} more</button>}
        </>
      )}
      <Confirm
        label="Delete files" disabled={ask.busy} yes="Delete files" onYes={remove}
        says={<>Delete {left.length === 1 ? "this file" : `these ${files(left.length)}`} ({diskBytes(bytes)})? You can’t undo this. Files that you added yourself, renamed or moved stay.</>}
      />
      {ask.busy && <p role="status">Deleting…</p>}
      <Failure error={ask.error} plain />
    </Section>
  )
}

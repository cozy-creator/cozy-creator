import { useQuery } from "@tanstack/react-query"
import { useDeferredValue, useState } from "react"
import { Link, useParams } from "react-router-dom"
import { useConnection } from "../../app/Connection"
import { useTo } from "../../app/Shell"
import { Tags } from "../../ui/Tags"
import { Failure, Section } from "../common"
import { bytes, shown, stamp } from "../format"
import { LibraryFrame, SeesPublic } from "./Library"
import { useOffsetList } from "./usePagedList"

const DATASETS_PAGE = 50

export function Datasets() {
  const { client } = useConnection()
  const to = useTo()
  const [typed, setTyped] = useState("")
  const q = useDeferredValue(typed.trim())
  const { items: datasets, loaded, updating, error, remaining, hasMore, loadingMore, loadMore } = useOffsetList({
    queryKey: ["datasets", q],
    pageSize: DATASETS_PAGE,
    fetchPage: (offset, signal) => client.datasets(q, DATASETS_PAGE, signal, offset),
    itemsOf: (page) => page.datasets,
    remainingOf: (page, count) => Math.max(0, page.search.total - count),
    keyOf: (ds) => `${ds.org}/${ds.name}`,
  })
  return (
    <LibraryFrame on="datasets">
      <div className="row center">
        <input
          className="field wide"
          aria-label="Search datasets"
          placeholder="Search datasets, tags, or org/name"
          spellCheck={false}
          value={typed}
          onChange={(event) => setTyped(event.target.value)}
        />
      </div>
      <SeesPublic />
      <Failure error={error} lead="Couldn't load datasets" />
      <ul className={updating ? "list is-updating" : "list"}>
        {datasets.map((ds) => {
          const id = `${ds.org}/${ds.name}`
          return (
            <li key={id}>
              <Link to={to(`datasets/${encodeURIComponent(id)}`)}>
                <b>{shown(id)}</b>
                <small>
                  {[
                    ds.private ? "private" : "public",
                    `${ds.releases} release${ds.releases === 1 ? "" : "s"}`,
                    `${ds.snapshots} snapshot${ds.snapshots === 1 ? "" : "s"}`,
                    ds.license || undefined,
                  ]
                    .filter(Boolean)
                    .join(" · ")}{" "}
                  <Tags tags={ds.tags} />
                </small>
              </Link>
            </li>
          )
        })}
      </ul>
      {!loaded && !error && <p className="muted">Loading…</p>}
      {loaded && !updating && !datasets.length && <p className="muted">{q ? `No datasets match “${q}”.` : "No datasets to show."}</p>}
      {hasMore && (
        <button type="button" className="tb" disabled={loadingMore} onClick={loadMore}>
          {loadingMore ? "Loading…" : `Show ${remaining} more`}
        </button>
      )}
    </LibraryFrame>
  )
}

export function DatasetDrawer() {
  const { name = "" } = useParams()
  const { client } = useConnection()
  const to = useTo()
  const { data, error } = useQuery({
    queryKey: ["dataset", name],
    queryFn: ({ signal }) => client.dataset(name, signal),
    enabled: Boolean(name),
    staleTime: 60_000,
  })
  return (
    <LibraryFrame on="datasets" title={shown(name)} back={to("datasets")}>
      <Failure error={error} lead="Couldn't load dataset" />
      {data && (
        <>
          {data.dataset.description && <p>{data.dataset.description}</p>}
          <p className="muted">
            {[
              data.dataset.private ? "private" : "public",
              data.dataset.license || undefined,
              data.dataset.created_at ? stamp(data.dataset.created_at) : undefined,
            ]
              .filter(Boolean)
              .join(" · ")}{" "}
            <Tags tags={data.dataset.tags} />
          </p>
          {data.releases.length > 0 && (
            <Section title="Releases">
              <table className="grid">
                <tbody>
                  {data.releases.map((rel) => (
                    <tr key={rel.version}>
                      <td className="nm">{rel.version}</td>
                      <td>{rel.visibility}</td>
                      <td>{rel.file_count} files</td>
                      <td>{bytes(Math.max(0, rel.total_bytes))}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Section>
          )}
          {data.snapshots.length > 0 && (
            <Section title="Snapshots">
              <table className="grid">
                <tbody>
                  {data.snapshots.map((snap) => (
                    <tr key={snap.id}>
                      <td className="nm">{snap.id.slice(0, 19)}</td>
                      <td>{snap.file_count} files</td>
                      <td>{bytes(Math.max(0, snap.total_bytes))}</td>
                      <td>{snap.releases.join(", ") || "unreleased"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Section>
          )}
        </>
      )}
    </LibraryFrame>
  )
}

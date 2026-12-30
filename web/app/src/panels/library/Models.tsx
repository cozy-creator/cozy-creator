import { useQuery, useQueryClient } from "@tanstack/react-query"
import { useDeferredValue, useState } from "react"
import { Link, useNavigate, useParams } from "react-router-dom"
import { accountQuery } from "../../api/queries"
import { useConnection } from "../../app/Connection"
import { useTo } from "../../app/Shell"
import type { ModelCheckpoint, ModelDetail, ModelEdit, Submitted } from "../../api/calcifer"
import { here } from "../../ui/inPlace"
import { NSFW, Tags, isNsfw, useShowNsfw } from "../../ui/Tags"
import { Confirm, Failure, Section, useAsk, useDevMode, useSignedIn } from "../common"
import { bytes, shown, stamp } from "../format"
import { OnMachine } from "../machines/OnMachine"
import { LibraryFrame, SeesPublic } from "./Library"
import { useOffsetList } from "./usePagedList"

const MODELS_PAGE = 50

/** Follows what the ask became: a project's run (an upload of its run's output), else a job, which its machine shows (cl-1028). */
function useFollowRun() {
  const navigate = useNavigate()
  const to = useTo()
  return ({ run }: Submitted) => navigate(to(run.project_id ? `runs/${run.number}` : `machines/${run.machine ?? "local"}`))
}

/** Said over a list of models that this computer keeps the cards of. */
export const SEEN_HERE = "The Hub isn't answering. These are the models this computer has seen. There may be newer versions, and others."

export function Models() {
  const { client } = useConnection()
  const to = useTo()
  const [typed, setTyped] = useState("")
  const q = useDeferredValue(typed.trim())
  const [showNsfw] = useShowNsfw()
  const { items: models, pages, loaded, updating, error, remaining, hasMore, loadingMore, loadMore } = useOffsetList({
    queryKey: ["models", q, showNsfw],
    pageSize: MODELS_PAGE,
    fetchPage: (offset, signal) => client.models(q, MODELS_PAGE, signal, { noTag: showNsfw ? undefined : NSFW, offset }),
    itemsOf: (page) => page.models,
    remainingOf: (page) => page.older,
    keyOf: (found) => found.model,
  })
  return (
    <LibraryFrame on="models">
      <div className="row center">
        <input className="field wide" aria-label="Search models" placeholder="Search models, tags, or org/name" spellCheck={false} value={typed} onChange={(event) => setTyped(event.target.value)} />
      </div>
      <SeesPublic />
      <Failure error={error} lead="Couldn't search models" />
      {pages?.some((page) => page.kept) && <p className="muted">{SEEN_HERE}</p>}
      <ul className={updating ? "list is-updating" : "list"}>
        {models
          .filter((found) => showNsfw || !isNsfw(found.tags))
          .map((found) => (
            <li key={found.model}>
              <Link to={to(`models/${encodeURIComponent(found.model)}`)}>
                <b>{shown(found.model)}</b>
                <small>
                  {[found.private && "private", found.family, found.author?.name].filter(Boolean).join(" · ")}{" "}
                  <Tags tags={found.tags} />
                </small>
              </Link>
            </li>
          ))}
      </ul>
      {!loaded && !error && <p className="muted">Loading…</p>}
      {loaded && !updating && !models.length && <p className="muted">{q ? `No models match “${q}”.` : "No models to show."}</p>}
      {hasMore && (
        <button type="button" className="tb" disabled={loadingMore} onClick={loadMore}>
          {loadingMore ? "Loading…" : `Show ${remaining} more`}
        </button>
      )}
    </LibraryFrame>
  )
}

function Publish({ name, checkpoints, onDone }: { name: string; checkpoints: ModelCheckpoint[]; onDone: () => void }) {
  const { client } = useConnection()
  const ask = useAsk()
  const [version, setVersion] = useState("")
  const [chosen, setChosen] = useState<Set<string>>(new Set())
  return (
    <>
      <p className="muted">Pick one checkpoint per precision for the public release.</p>
      <table className="grid">
        <tbody>
          {checkpoints.map((checkpoint) => (
            <tr key={checkpoint.checkpoint}>
              <td>
                <input
                  type="checkbox"
                  aria-label={`Include the ${checkpoint.lane} checkpoint from ${stamp(checkpoint.created_at)}`}
                  checked={chosen.has(checkpoint.checkpoint)}
                  onChange={(event) => {
                    const next = new Set(chosen)
                    if (event.target.checked) next.add(checkpoint.checkpoint)
                    else next.delete(checkpoint.checkpoint)
                    setChosen(next)
                  }}
                />
              </td>
              <td className="nm">{checkpoint.lane}</td>
              <td>{bytes(checkpoint.bytes)}</td>
              <td>{stamp(checkpoint.created_at)}</td>
              <td>{checkpoint.releases.length ? checkpoint.releases.join(", ") : "private"}</td>
              <td className="end">
                <DeleteCheckpoint name={name} checkpoint={checkpoint} onDone={onDone} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="row center">
        <input className="field" spellCheck={false} aria-label="Version" placeholder="Version, like 0.1.0" value={version} onChange={(event) => setVersion(event.target.value)} />
        <Confirm
          label="Publish"
          danger={false}
          disabled={ask.busy || !version.trim() || !chosen.size}
          says={`Publish ${shown(name)} ${version.trim()} with ${chosen.size} ${chosen.size === 1 ? "precision" : "precisions"}? Its checkpoints can't change after this, but you can make the release private later.`}
          yes="Publish"
          onYes={() =>
            void ask.run(async () => {
              const released = await client.modelPublish(name, version.trim(), [...chosen])
              if (released.warnings?.length) here(released.warnings.join(" "))
              setVersion("")
              setChosen(new Set())
              onDone()
            })
          }
        />
      </div>
      <Failure error={ask.error} lead="Couldn't publish the release" />
    </>
  )
}

function DeleteCheckpoint({ name, checkpoint, onDone }: { name: string; checkpoint: ModelCheckpoint; onDone: () => void }) {
  const { client } = useConnection()
  const ask = useAsk()
  if (checkpoint.releases.length) return null
  return (
    <>
      <Confirm
        label="Delete"
        disabled={ask.busy}
        says={`Delete this private ${checkpoint.lane} checkpoint of ${shown(name)}? No release uses it. This can't be undone.`}
        yes="Delete checkpoint"
        onYes={() =>
          void ask.run(async () => {
            await client.deleteModelCheckpoint(name, checkpoint.checkpoint)
            onDone()
          })
        }
      />
      <Failure error={ask.error} />
    </>
  )
}

/** Its owner's family and tags. Picking "from its weights" (or none) clears the label; a checkpoint needs no family, a LoRA one to run. */
function Labels({ name, detail }: { name: string; detail: ModelDetail }) {
  const { client } = useConnection()
  const queries = useQueryClient()
  const ask = useAsk()
  const [adding, setAdding] = useState("")
  const { data: known } = useQuery({ queryKey: ["families"], queryFn: ({ signal }) => client.families(signal), staleTime: Infinity })
  const label = detail.family_from === "owner" ? detail.family : undefined
  const families = [...new Set([...(known?.families ?? []), ...(label ? [label] : [])])].sort()
  const tags = detail.tags ?? []
  const edit = (change: ModelEdit) =>
    void ask.run(async () => {
      const edited = await client.editModel(name, change)
      if (edited.warnings?.length) here(edited.warnings.join(" "))
      queries.setQueryData(["model", name], edited.model)
      void queries.invalidateQueries({ queryKey: ["models"] })
    })
  const none = detail.weights_family ? `${detail.weights_family} (from its weights)` : detail.kind === "lora" ? "None (a LoRA needs one to run)" : "None"
  const add = () => {
    const tag = adding.trim()
    if (tag) edit({ add_tags: [tag] })
    setAdding("")
  }
  return (
    <div className="stack">
      <label>
        Family
        <select className="field" value={label ?? ""} disabled={ask.busy} onChange={(event) => edit({ family: event.target.value || "none" })}>
          <option value="">{none}</option>
          {families.map((family) => (
            <option key={family} value={family}>
              {family}
            </option>
          ))}
        </select>
      </label>
      <label className="row center">
        <input type="checkbox" checked={tags.includes(NSFW)} disabled={ask.busy} onChange={(event) => edit(event.target.checked ? { add_tags: [NSFW] } : { remove_tags: [NSFW] })} />
        NSFW (it can make sexual or nude images, even when not asked to)
      </label>
      <div className="row center">
        <Tags tags={tags} onRemove={(tag) => edit({ remove_tags: [tag] })} />
        <input
          className="field"
          aria-label="Add a tag"
          placeholder="Add a tag"
          spellCheck={false}
          value={adding}
          disabled={ask.busy}
          onChange={(event) => setAdding(event.target.value)}
          onKeyDown={(event) => event.key === "Enter" && add()}
        />
        <button type="button" className="tb" disabled={ask.busy || !adding.trim()} onClick={add}>
          Add
        </button>
      </div>
      <Failure error={ask.error} lead="Couldn't save the change" />
    </div>
  )
}

function Releases({ detail, signedIn, onDone }: { detail: ModelDetail; signedIn: boolean; onDone: () => void }) {
  const { client } = useConnection()
  const ask = useAsk()
  return (
    <>
      <table className="grid">
        <tbody>
          {detail.releases.flatMap((release) =>
            release.lanes.map((lane, at) => (
              <tr key={`${release.version}:${lane.lane}`}>
                <td className="nm">{at === 0 ? `${release.version}${release.visibility === "private" ? " (private)" : ""}` : ""}</td>
                <td className="nm">{lane.lane}</td>
                <td>{bytes(lane.bytes)}</td>
                <td>{at === 0 && release.created_at ? stamp(release.created_at) : ""}</td>
                <td className="end">
                  {at === 0 && signedIn && detail.checkpoints.length > 0 && release.visibility === "public" && (
                    <Confirm
                      label="Unpublish"
                      disabled={ask.busy}
                      says={`Make ${shown(detail.model)} ${release.version} private? Copies already downloaded stay where they are.`}
                      yes="Make private"
                      onYes={() => void ask.run(async () => {
                        await client.modelUnpublish(detail.model, release.version)
                        onDone()
                      })}
                    />
                  )}
                  {at === 0 && signedIn && detail.checkpoints.length > 0 && (
                    <Confirm
                      label="Delete"
                      disabled={ask.busy}
                      says={`Delete release ${release.version} of ${shown(detail.model)}? You can't reuse that version number, and its checkpoints stay with the model.`}
                      yes="Delete release"
                      onYes={() =>
                        void ask.run(async () => {
                          await client.deleteModelRelease(detail.model, release.version)
                          onDone()
                        })
                      }
                    />
                  )}
                </td>
              </tr>
            )),
          )}
        </tbody>
      </table>
      {!detail.releases.length && <p className="muted">No releases yet, so it's private.</p>}
      <Failure error={ask.error} lead="Couldn't change the release" />
    </>
  )
}

export function ModelDrawer() {
  const { client } = useConnection()
  const queries = useQueryClient()
  const navigate = useNavigate()
  const to = useTo()
  const follow = useFollowRun()
  const signedIn = useSignedIn()
  const dev = useDevMode()
  const name = useParams().name ?? ""
  const { data, error } = useQuery({ queryKey: ["model", name], queryFn: ({ signal }) => client.model(name, signal) })
  const again = () => void queries.invalidateQueries({ queryKey: ["model", name] })
  const [release, setRelease] = useState("")
  const [lane, setLane] = useState("")
  const [quantizeLane, setQuantizeLane] = useState("")
  const [quantizePackage, setQuantizePackage] = useState("")
  const remove = useAsk()
  const member = Boolean(data?.checkpoints.length)
  const { data: who } = useQuery(accountQuery(client))
  // Also with no checkpoint left in it.
  const mine = member || Boolean(who && [who.account, ...who.orgs].includes(name.split("/")[0]))
  const lanes = [...new Set(data?.releases.flatMap((row) => row.lanes.map((held) => held.lane)))]
  const model = release ? `${name}@${release}` : name
  const from = data?.source?.replace(/^hf:\/\/([^@]+).*$/, "https://huggingface.co/$1")
  const page = from?.startsWith("https://") ? from : undefined

  return (
    <LibraryFrame on="models" title={shown(name)} back={to("models")}>
      <Failure error={error} lead={`Couldn't load ${shown(name)}`} />
      {data?.kept && <p className="muted">The Hub isn&apos;t answering. This is what this computer has seen of it. There may be newer versions.</p>}
      {data && (
        <p className="muted">
          {[data.family ?? (data.kind === "lora" && "No family set, so it can't run"), data.author && `by ${data.author.name}`, data.triggers?.length && `${data.triggers.length > 1 ? "triggers" : "trigger"}: ${data.triggers.map((trigger) => `“${trigger}”`).join(", ")}`, data.strength !== undefined && data.strength !== null && `strength ${data.strength}`]
            .filter(Boolean)
            .join(" · ")}{page && " · "}
          {page && <a className="more" href={page} target="_blank" rel="noreferrer noopener">Its page</a>}{" "}
          {!member && <Tags tags={data.tags} />}
        </p>
      )}
      {member && data && (
        <Section title="Family and tags">
          <Labels name={name} detail={data} />
        </Section>
      )}
      {data && <Section title="Download">
        <OnMachine
          body={{ model, ...(lane ? { lane } : {}) }}
          label="Download"
          quote={(body) => client.jobQuote("cozy/model_download", body)}
          ask={(body, key) => client.job("cozy/model_download", body, key)}
          onDone={follow}
          fold={{
            label: "Choose the version and the machine",
            children: (
              <div className="row center">
                <select className="field" aria-label="Release" value={release} onChange={(event) => setRelease(event.target.value)}>
                  <option value="">Newest release</option>
                  {data.releases.map((row) => (
                    <option key={row.version} value={row.version}>
                      {row.version}
                    </option>
                  ))}
                </select>
                <select className="field" aria-label="Precision" value={lane} onChange={(event) => setLane(event.target.value)}>
                  <option value="">Best for the machine</option>
                  {lanes.map((held) => (
                    <option key={held} value={held}>
                      {held}
                    </option>
                  ))}
                </select>
              </div>
            ),
          }}
        />
      </Section>}
      {data && !data.kept && <Section title="Releases"><Releases detail={data} signedIn={signedIn} onDone={again} /></Section>}
      {signedIn && (
        <>
          {dev && (
            <>
              <details className="sect">
                <summary>Quantize</summary>
                <div className="stack">
                  <label>
                    Precision
                    <input className="field" spellCheck={false} placeholder="fp8, int8, …" value={quantizeLane} onChange={(event) => setQuantizeLane(event.target.value)} />
                  </label>
                  <label>
                    Package
                    <input className="field" spellCheck={false} placeholder="org/name of the package that quantizes it" value={quantizePackage} onChange={(event) => setQuantizePackage(event.target.value)} />
                  </label>
                </div>
                <OnMachine
                  body={{ model, lane: quantizeLane.trim(), package: quantizePackage.trim() }}
                  label="Quantize"
                  disabled={!quantizeLane.trim() || !quantizePackage.trim()}
                  quote={(body) => client.jobQuote("cozy/model_quantize", body)}
                  ask={(body, key) => client.job("cozy/model_quantize", body, key)}
                  onDone={follow}
                />
              </details>
              {member && data && (
                <details className="sect" open>
                  <summary>Checkpoints and publishing</summary>
                  <Publish name={name} checkpoints={data.checkpoints} onDone={again} />
                </details>
              )}
            </>
          )}
          {mine && <Section title="Delete">
            <Confirm
              label={`Delete ${shown(name)}`}
              disabled={remove.busy}
              says={`Delete ${shown(name)} from the Hub, with every release and checkpoint? This can't be undone. Machines keep the copies they've downloaded.`}
              yes="Delete forever"
              onYes={() =>
                void remove.run(async () => {
                  await client.deleteModel(name)
                  void queries.invalidateQueries({ queryKey: ["models"] })
                  navigate(to("models"))
                })
              }
            />
            <Failure error={remove.error} lead="Couldn't delete the model" />
          </Section>}
        </>
      )}
    </LibraryFrame>
  )
}

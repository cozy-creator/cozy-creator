import { percentOf } from "../panels/format"
import { Icon, type IconName } from "../ui/Icon"
import { useSignal } from "../ui/signal"
import { useCanvasStore, useDraftTakes, useElement } from "./context"
import { Thumb } from "./Media"
import type { NodeRecord } from "./state"
import { takingOf } from "./shown"
import { useTakeNow } from "./TakeProgress"

const KIND_ICONS: Partial<Record<string, IconName>> = { image: "picture", video: "video", audio: "sound", text: "edit" }

/** Whether take `take` is nowhere in box `view`: neither landed nor on its way, nor a draft. */
export const isGone = (view: NodeRecord, take: string, drafts: readonly { id: string }[]) =>
  ![...(view.asset?.prefixes ?? []), ...takingOf(view), ...drafts].some((one) => one.id === take)

/** Something the assistant made, with its picture: `take` of the box with the id `box`, called `name` then, or that box as it is. A click goes
 *  there. `ended`: its work was over before it was done, so a take that isn't there was stopped. */
export function MadeCard({ box, name, take, ended }: { box: string; name: string; take?: string; ended?: boolean }) {
  const store = useCanvasStore()
  useSignal(store.names)
  const now = store.nameOfBox(box)
  const view = useElement(now ?? "")
  if (!now || !view) {
    return (
      <div className="made-card" data-gone>
        <span className="made-picture"><Icon name="trash" /></span>
        <span className="made-words"><b>{name}</b><small>Deleted</small></span>
      </div>
    )
  }
  return <Card name={now} view={view} made={take} ended={ended} />
}

function Card({ name, view, made, ended }: { name: string; view: NodeRecord; made?: string; ended?: boolean }) {
  const store = useCanvasStore()
  // Asked for once more, it shows that one.
  const take = useSignal(store.retaken).get(made ?? "") ?? made
  const { drafts, activeDraftId } = useDraftTakes(name)
  const version = view.asset?.prefixes?.find((one) => one.id === take)
  // Which takes a call starts is only told once they're made: till then the box says what it's making.
  const taking = version ? undefined : take === undefined ? takingOf(view).at(-1) : takingOf(view).find((one) => one.id === take)
  const draft = taking ? undefined : drafts.find((one) => one.id === (take ?? activeDraftId))
  const doing = useTakeNow(view, taking?.run).now
  // A draft shows what it's made from, pale.
  const picture = take === undefined && !draft && !taking ? view.asset?.prefixes?.find((one) => one.number === view.asset?.version)?.main : version?.main
  const pale = draft || taking ? store.mentionedPictures(name).find((ghost) => ghost.sha256)?.sha256 : undefined
  const sha256 = picture && picture.field !== "text" && picture.field !== "audio" ? picture.sha256 : pale
  const stopped = ended && take !== undefined && isGone(view, take, drafts)
  const number = version?.number ?? taking?.number
  const go = () => {
    store.ports.openHere(name)
    if (draft) store.selectDraftTake(name, draft.id)
    else if (version) store.pickTake(name, version.number)
    else if (taking) store.watchTake(name, taking.id)
  }
  return (
    <div className="made-card" data-draft={draft ? true : undefined} data-taking={taking ? true : undefined}>
      <button type="button" className="made-go" onClick={go}>
        <span className="made-picture">{sha256 ? <Thumb sha256={sha256} cardWidth={160} exact /> : <Icon name={KIND_ICONS[view.asset?.kind ?? ""] ?? "picture"} />}</span>
        <span className="made-words">
          <b>{[name, draft ? "draft" : number !== undefined && `take ${number}`].filter(Boolean).join(", ")}</b>
          {taking && <small role="status">{doing.phase}{doing.share !== undefined && ` ${percentOf(doing.share)}%`}</small>}
          {version?.failure && <small className="made-failed">Couldn't be rendered</small>}
          {take !== undefined && !version && !taking && !draft && <small>{stopped ? "Stopped" : "This take was deleted"}</small>}
        </span>
      </button>
      {stopped && (
        <button type="button" className="tb canvas-control" onClick={() => store.retake(name, made!)}>Retry</button>
      )}
    </div>
  )
}

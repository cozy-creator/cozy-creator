import { useQuery } from "@tanstack/react-query"
import { useRef } from "react"
import { machinesQuery } from "../../api/queries"
import { useConnection } from "../../app/Connection"
import { CameBack } from "../../panels/machines/End"
import { cameBackNew } from "../../panels/machines/words"
import { Icon } from "../../ui/Icon"
import { say } from "../../ui/notes"
import { useSignal } from "../../ui/signal"
import { AssetEdit } from "../AssetEdit"
import { autoWords, type CardViewModel, compactAutoWords, shapeFallback } from "../cardViewModel"
import { carryOnMove } from "../carry"
import { ClipLine } from "../ClipLine"
import { useCanvasStore } from "../context"
import { fieldsOf } from "../controls"
import { AsksNotice, NoRoomNotice } from "../NoRoom"
import { ratioWords } from "../ratios"
import { CloseInPlace, RenderOnNew, useClosesInPlace } from "../RenderOnNew"
import { SlowNotice } from "../RenderTime"
import { Segments } from "../Segments"
import { activeTakeOf, ratioOf, shownOf, valuesOf } from "../shown"
import { isRenderAsked, type NodeRecord } from "../state"
import { TakeDetails } from "../TakeDetails"
import { chipWords, piecesOf, rowsIn, took } from "../text"
import { ToolLine } from "../ToolLine"

/** The take shown, as words mention it: `<Kyogre_3.2>`, its one name. A click copies it; dragged onto a box or into a prompt it's a mention,
 *  as a box dragged is. */
function TakeName({ view }: { view: NodeRecord }) {
  const number = shownOf(view)?.number
  if (!view.asset || number === undefined) return null
  const name = `${view.localName}.${number}`
  return (
    <div className="take-name">
      <button
        type="button"
        className="chip canvas-control"
        title={`Copy <${name}>`}
        onPointerDown={(event) => carryOnMove(event.nativeEvent, { name }, event.currentTarget)}
        onClick={() => void navigator.clipboard?.writeText(`<${name}>`).then(() => say(`Copied <${name}>`), () => say(`<${name}>`))}
      >
        {chipWords(name)}
      </button>
    </div>
  )
}

/** The rows of a group that adds up, each as wide as it lasts, or a cut's pieces. Read only: a row goes to the box's words, a piece plays from there. */
function Bar({ view, name }: { view: NodeRecord; name: string }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  const group = view.asset && fieldsOf(view.asset, tools).find((field) => field.type === "group" && field.members?.some((member) => member.total))
  const total = group?.members?.find((member) => member.total)
  const rows = group ? rowsIn(valuesOf(view)[group.field]) : []
  if (total && rows.length) {
    const lasts = (row: Record<string, unknown>) => Number(row[total.field]) || Number(total.default) || 1
    return (
      <div className="beats">
        {rows.map((row, i) => (
          <button key={i} type="button" className="canvas-control" style={{ flexGrow: lasts(row) }} onClick={() => store.patchUi(name, { hereWords: true })}>
            {lasts(row)}
            {total.unit ?? ""}
          </button>
        ))}
      </div>
    )
  }
  const pieces = piecesOf(valuesOf(view))
  if (!pieces.length) return null
  const lasts = pieces.map((piece) => {
    const held = store.get(piece)
    return (held && shownOf(held)?.duration_ms) || 0
  })
  return (
    <div className="beats">
      {pieces.map((piece, i) => (
        <button
          key={i}
          type="button"
          className="canvas-control"
          style={{ flexGrow: lasts[i] || 1 }}
          title={piece}
          onClick={() => store.seek(name, lasts.slice(0, i).reduce((sum, ms) => sum + ms, 0) / 1000)}
        >
          {piece}
        </button>
      ))}
    </div>
  )
}

function Act({ label, onClick, opens, box }: { label: string; onClick: () => void; opens?: boolean; box?: string }) {
  return (
    <button type="button" className="act canvas-control" aria-expanded={opens} data-box={box} onClick={onClick}>
      {label}
    </button>
  )
}

/** Waiting for a machine, Render on a new rental opened under it: the product chosen, its price for this render, agreed in place (cl-1066).
 *  Closes on its ✕, Escape, or a click whose press began outside it and its opener. */
function WaitsNotice({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  const own = useRef<HTMLDivElement>(null)
  const open = Boolean(view.ui.waiting && view.ui.newOpen)
  const close = () => store.patchUi(name, { newOpen: undefined })
  useClosesInPlace(
    open,
    (element) => Boolean(own.current?.contains(element) || element.closest(".act[data-box]")?.getAttribute("data-box") === name),
    close,
  )
  if (!open) return null
  return (
    <div ref={own} className="status new-notice canvas-control" role="group" aria-label="Render on a new rental">
      <RenderOnNew name={name} waiting={view.ui.waiting} onDone={close} />
      <CloseInPlace onClose={close} />
    </div>
  )
}

/** Whether `<Status>` has a live recovery or stall notice to display even outside an expanded draft footer. */
export function hasStatusNotice(view: NodeRecord, will: string | null | undefined): boolean {
  if (will) return true
  const asset = view.asset
  if (!asset) return false
  return Boolean(
    view.ui.waiting ||
      (asset.standing === "making" && view.run?.stalled) ||
      view.ui.noRoom ||
      view.ui.noMachine ||
      view.ui.asks,
  )
}

function NoMachineNotice({ line }: { line: string }) {
  const store = useCanvasStore()
  const { client } = useConnection()
  const { data } = useQuery(machinesQuery(client))
  const back = data?.machines.find((machine) => cameBackNew(machine) && line === machine.broken?.message)
  if (back) return <CameBack machine={back} />
  return (
    <div className="status mak">
      {line} <Act label="Machines" onClick={store.ports.askMachine} />
    </div>
  )
}

/** What it says under its media: how far an import or a run is, and what's wrong and what to do about it. Never a hash. */
export function Status({ view, name }: { view: NodeRecord; name: string }) {
  const store = useCanvasStore()
  const will = store.nameWillBe(name)
  if (will) return <div className="status">Will be {will}</div>
  const asset = view.asset
  if (!asset) return null
  if (view.ui.waiting) {
    return (
      <>
        <div className="status mak">
          Waits for a machine <Act label="Machines" onClick={store.ports.askMachine} />{" "}
          <Act
            label="Render on a new rental"
            opens={Boolean(view.ui.newOpen)}
            box={name}
            onClick={() => store.patchUi(name, { newOpen: !view.ui.newOpen || undefined })}
          />
        </div>
        <WaitsNotice name={name} view={view} />
      </>
    )
  }
  // How far it's got is on its picture, in one line, and an Edit's film on its own bar: here, only what's to be done about it.
  if (asset.standing === "making") {
    const stalled = view.run?.stalled
    if (!stalled) return null
    const since = took(Math.max(0, Date.now() - stalled.since_ms))
    return (
      <div className="status bad">
        Stalled {since} on {stalled.machine}{" "}
        <Act
          label="Cancel"
          onClick={() => {
            const target = activeTakeOf(view, view.run?.number)
            if (target) store.cancelTake(asset.name, target)
            else store.cancelRender(asset.name)
          }}
        />
      </div>
    )
  }
  // Its models fit on none of its machines' disks (cl-1175): how much room it lacks, and the ways out.
  if (view.ui.noRoom) return <NoRoomNotice key={view.ui.noRoom.missed?.line} name={name} held={view.ui.noRoom} />
  if (view.ui.asks) return <AsksNotice key={view.ui.asks.missed?.line} name={name} asks={view.ui.asks} />
  // Its machines lack a GPU or memory for it (cl-1279, cl-1585): why, and where to get one that can run it.
  if (view.ui.noMachine) {
    return <NoMachineNotice line={view.ui.noMachine.line} />
  }
  if (view.ui.queued || isRenderAsked(view)) return null
  // A failure is its toast; unavailable media is labelled by the media view.
  return null
}

/** The shape a box makes, by its corner: the one set, else Auto. Open, the one set has an × that takes it back to Auto. Being pulled, the middle says it. */
function ShapeLine({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  const field = view.asset && fieldsOf(view.asset, tools).find((held) => held.type === "shape")
  if (!field || view.ui.shape) return null
  const held = store.valueOf(name, field.field)
  const fallback = shapeFallback(field)
  if (typeof held !== "string" || !ratioOf(held)) {
    const full = field.auto ? autoWords(view) : ratioWords(fallback)
    return (
      <span className="ratio-rest" title={full}>
        {field.auto ? compactAutoWords(view) : ratioWords(fallback)}
      </span>
    )
  }
  return (
    <span className="ratio-rest">
      {ratioWords(held)}
      {view.ui.here && (
        <button
          type="button"
          className="ratio-clear canvas-control"
          aria-label={field.auto ? "Auto shape" : `Reset aspect ratio to ${fallback}`}
          title={field.auto ? "Use automatic aspect ratio" : `Reset to ${fallback}`}
          onClick={() => (field.auto ? store.unshape(name, field.field) : void store.setField(name, field.field, fallback))}
        >
          <Icon name="close" />
        </button>
      )}
    </span>
  )
}

/** Focus row directly under the viewer: video segments, tool line / take details, shape line, and refusal notice.
 *  Renders a fragment so each element stays a direct grid child of `.card.focus-card`. */
export function FocusControlsRow({
  name,
  view,
  width,
  vm,
}: {
  name: string
  view: NodeRecord
  width: number
  vm: CardViewModel
}) {
  return (
    <>
      {vm.plays && <Segments name={name} view={view} />}
      {vm.showToolLine && <ToolLine name={name} view={view} width={width} />}
      {vm.showTakeDetails && <TakeDetails name={name} view={view} versionNumber={vm.inspectedVersion} />}
      {vm.showShapeLine && <ShapeLine name={name} view={view} />}
      {vm.refusedMessage && <div className="refused-line">{vm.refusedMessage}</div>}
    </>
  )
}

/** Focus bottom footer (`.here-under`): slow-run notice, parameter controls, take chip, and render status.
 *  Renders a fragment so `.here-under` stays a direct grid child of `.card.focus-card`. */
export function FocusFooter({ name, view, vm }: { name: string; view: NodeRecord; vm: CardViewModel }) {
  const store = useCanvasStore()
  const standaloneStatus = !vm.showUnder && !vm.isCropping && Boolean(view.asset) && hasStatusNotice(view, store.nameWillBe(name))
  const showStandalone = vm.showStandaloneSlowNotice || standaloneStatus
  return (
    <>
      {/* Slow here or run-status recovery when nothing else sits under the box (cl-1004, cl-1340). */}
      {showStandalone && (
        <div className="here-under canvas-control">
          <div className="here-all">
            {vm.showStandaloneSlowNotice && <SlowNotice name={name} view={view} />}
            {standaloneStatus && <Status view={view} name={name} />}
          </div>
        </div>
      )}
      {vm.showUnder && (
        <div className="here-under canvas-control">
          <div className="here-all">
            {vm.showUnderBody && (
              <>
                {/* Slow here, opened from Render's row: first under the frame (cl-1004). */}
                <SlowNotice name={name} view={view} />
                {vm.showBar && <Bar view={view} name={name} />}
                {/* Looking at a take an image tool made, hide its tool and words: they belong to the next take. */}
                {/* With no tool, a picture or a video asks nothing and has nothing to render (Paul, 11-12). */}
                {vm.showAssetEdit && <AssetEdit name={name} view={view} editing={vm.editing} />}
                {vm.showAssetEdit && <ClipLine name={name} view={view} />}
                {vm.showTakeName && <TakeName view={view} />}
                {vm.showStatus && <Status view={view} name={name} />}
              </>
            )}
          </div>
        </div>
      )}
    </>
  )
}

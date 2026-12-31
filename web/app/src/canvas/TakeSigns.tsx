import { useRef } from "react"
import { createPortal } from "react-dom"
import { useConnection } from "../app/Connection"
import { Icon } from "../ui/Icon"
import { useSignal } from "../ui/signal"
import { UpscaleSign } from "./card/UpscaleSign"
import { lookupTool } from "./autoRoute"
import { useCompare } from "./CompareTakes"
import { useCanvasStore } from "./context"
import { actionsOn, upscales } from "./finished"
import { useFocusLayer } from "./FocusFrame"
import { downloadable } from "./Media"
import { shownOf, watched } from "./shown"
import type { NodeRecord } from "./state"
import { versionIn } from "./versions"
import "./TakeSigns.css"

/** What's done with a finished take, on it: there under the pointer, for the keys, and where nothing hovers. The rest is in its menu, a right
 *  click's on the picture and on its tile alike. */
export function TakeSigns({ name, view, crop }: { name: string; view: NodeRecord; crop?: () => void }) {
  const store = useCanvasStore()
  const { client } = useConnection()
  const tools = useSignal(store.tools)
  const layer = useFocusLayer()
  const more = useRef<HTMLButtonElement>(null)
  const shown = watched(view) ? null : shownOf(view)
  const number = shown?.number
  const take = number === undefined ? undefined : versionIn(view.asset, number)
  const compare = useCompare(view, number)
  if (!shown || !view.asset || !layer?.overlay) return null
  const upscale = take?.id ? actionsOn(view, tools).find((action) => upscales(action.tool)) : undefined
  const video = view.asset.kind === "video"
  const saves = downloadable(shown) && store.projectId
  return createPortal(
    <div className="take-signs canvas-control" role="toolbar" aria-label={number === undefined ? `What to do with ${name}` : `What to do with take ${number}`}>
      {view.asset.tool && (
        <button type="button" title={video ? "Write what changes in this clip" : "Write what changes, from this take on"} onClick={() => store.beginImageEdit(name)}>
          <Icon name="edit" />
          {video ? "Change" : "Go on"}
        </button>
      )}
      {video && number !== undefined && lookupTool(tools, view.asset.tool, "video")?.pickup && (
        <button type="button" title="Write what happens after this clip" onClick={() => void store.goOn(name, number)}>
          <Icon name="goOn" />
          Go on
        </button>
      )}
      {upscale && number !== undefined && (
        <button
          type="button"
          title={upscale.does}
          onClick={(event) => {
            const at = event.currentTarget.getBoundingClientRect()
            store.acting.set({ name, number, action: upscale, x: at.left, y: at.top })
          }}
        >
          <Icon name="grow" />
          {upscale.label}
        </button>
      )}
      {take && <UpscaleSign name={name} take={take} />}
      {crop && (
        <button type="button" title="Crop or expand it" onClick={crop}>
          <Icon name="crop" />
          Crop
        </button>
      )}
      {compare && (
        <button type="button" title="Compare it with another take" aria-haspopup="dialog" onClick={compare}>
          <Icon name="compare" />
          Compare
        </button>
      )}
      {saves && (
        <button type="button" title="Download it" onClick={() => client.download(client.file(store.projectId!, shown.path), number === undefined ? view.localName : `${view.localName}.${number}`)}>
          <Icon name="download" />
          Download
        </button>
      )}
      <button
        ref={more}
        type="button"
        className="more"
        aria-label="What can be done with this take"
        title="More"
        aria-haspopup="menu"
        onClick={() => {
          const at = more.current!.getBoundingClientRect()
          store.menu.set({ name, number, x: at.left, y: at.top })
        }}
      >
        <Icon name="more" />
      </button>
    </div>,
    layer.overlay,
  )
}

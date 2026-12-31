import { useCallback, useState } from "react"
import type { MainFile } from "../api/calcifer"
import { useConnection } from "../app/Connection"
import { Menu } from "../ui/Menu"
import { useSignal } from "../ui/signal"
import { useBoard } from "./board/context"
import { useCanvasStore, useElement } from "./context"
import { lookupTool } from "./autoRoute"
import { isFramed } from "./cardViewModel"
import { actionsOn, upscales } from "./finished"
import { downloadable } from "./Media"
import { shownOf } from "./shown"
import { playsOf, versionIn } from "./versions"

/** What can be done with a finished take, at the top of its menu: what changes it asks for the rest first, what makes something else is a box beside it. */
function TakeActions({ name, number, x, y, close }: { name: string; number?: number; x: number; y: number; close(): void }) {
  const store = useCanvasStore()
  const view = useElement(name)
  const tools = useSignal(store.tools)
  const take = number ?? (view && shownOf(view)?.number)
  const id = take === undefined ? undefined : versionIn(view?.asset, take)?.id
  const actions = view ? actionsOn(view, tools, number).filter((action) => id || !upscales(action.tool)) : []
  if (!actions.length) return null
  return (
    <>
      {actions.map((action) => (
        <button
          key={action.tool.id}
          type="button"
          role="menuitem"
          title={action.does}
          data-take-action={action.tool.id}
          onClick={() => {
            close()
            if (action.same && take !== undefined) store.acting.set({ name, number: take, action, x, y })
            else store.makeFromTake(name, take, action)
          }}
        >
          {action.label}
        </button>
      ))}
      <hr className="asset-menu-sep" role="separator" />
    </>
  )
}

/** A right click on a box, or its "More" button: what can be done with the take it shows, Download, its star, a copy of it, its name, and gone. On a take,
 *  the first two. */
export function AssetMenu() {
  const store = useCanvasStore()
  const menu = useSignal(store.menu)
  return menu ? <BoxMenu key={`${menu.name}:${menu.number}:${menu.x}:${menu.y}`} name={menu.name} x={menu.x} y={menu.y} number={menu.number} /> : null
}

function BoxMenu({ name, x, y, number }: { name: string; x: number; y: number; number?: number }) {
  const { client } = useConnection()
  const store = useCanvasStore()
  const board = useBoard()
  const view = useElement(name)
  const [selected] = useState(() => board.getNodes().filter((node) => node.selected).map((node) => node.data.name))
  const tools = useSignal(store.tools)
  const close = useCallback(() => store.menu.set(null), [store])
  const asset = view?.asset
  // The box saves as its name, `hei.png`; a take as its version's, `hei.2.png`.
  const file: MainFile | null | undefined = number === undefined ? view && shownOf(view) : playsOf(versionIn(asset, number))
  const download = file && downloadable(file) && store.projectId && (
    <button
      type="button"
      role="menuitem"
      onClick={() => {
        client.download(client.file(store.projectId!, file.path), number === undefined ? name : `${name}.${number}`)
        close()
      }}
    >
      Download
    </button>
  )
  if (number !== undefined) {
    const framed = isFramed(asset) && view?.ui.here
    return (
      <Menu x={x} y={y} label={`${name}.${number}'s menu`} close={close}>
        {framed && asset?.tool && file && (
          <button
            type="button"
            role="menuitem"
            onClick={() => {
              close()
              store.beginImageEdit(name, number)
            }}
          >
            {asset.kind === "video" ? "Change this take" : "Go on from this take"}
          </button>
        )}
        {framed && asset?.kind === "video" && file && lookupTool(tools, asset.tool, "video")?.pickup && (
          <button
            type="button"
            role="menuitem"
            onClick={() => {
              close()
              void store.goOn(name, number)
            }}
          >
            Go on from this take
          </button>
        )}
        <TakeActions name={name} number={number} x={x} y={y} close={close} />
        {download}
        {framed && asset?.prefixes?.some((take) => take.number === number) && (
          <>
            <hr className="asset-menu-sep" role="separator" />
            <button
              type="button"
              role="menuitem"
              className="danger"
              onClick={() => {
                store.discardTake(name, number)
                close()
              }}
            >
              {asset.tool || asset.prefixes.filter((take) => !take.failure).length > 1 ? "Delete this take" : `Delete this ${asset.kind === "video" ? "video" : "picture"} and its box`}
            </button>
          </>
        )}
      </Menu>
    )
  }
  // On one of several that are selected, it's for all of them.
  if (selected.length > 1 && selected.includes(name)) {
    const all = selected.flatMap((one) => store.get(one)?.asset ?? [])
    const on = !all.every((one) => one.starred)
    const rows: [string, () => void][] = [
      [on ? "Star" : "Unstar", () => selected.forEach((one) => store.star(one, on))],
      ["Duplicate", () => store.ports.duplicate(selected)],
      ["Delete", () => store.remove(selected)],
    ]
    return (
      <Menu x={x} y={y} label={`The menu of ${selected.length} boxes`} close={close}>
        {rows.map(([label, run]) => (
          <button key={label} type="button" role="menuitem" className={label === "Delete" ? "danger" : undefined} onClick={() => { run(); close() }}>
            {label} {selected.length} boxes
          </button>
        ))}
      </Menu>
    )
  }
  return (
    <Menu x={x} y={y} label={`${name}'s menu`} close={close}>
      <TakeActions name={name} x={x} y={y} close={close} />
      {download}
      {asset && asset.kind === "text" && (
        <>
          <button
            type="button"
            role="menuitem"
            onClick={() => {
              store.toggleCollapsed(name)
              close()
            }}
          >
            {view?.ui.collapsed ? "Expand" : "Collapse"}
          </button>
        </>
      )}
      {asset && (
        <button
          type="button"
          role="menuitem"
          onClick={() => {
            store.star(name, !asset.starred)
            close()
          }}
        >
          {asset.starred ? "Unstar" : "Star"}
        </button>
      )}
      {asset && (
        <button
          type="button"
          role="menuitem"
          onClick={() => {
            store.ports.duplicate([name])
            close()
          }}
        >
          Duplicate
        </button>
      )}
      <button
        type="button"
        role="menuitem"
        onClick={() => {
          store.openName(name)
          close()
        }}
      >
        Rename
      </button>
      {asset && (
        <>
          <hr className="asset-menu-sep" role="separator" />
          <button
            type="button"
            role="menuitem"
            className="danger"
            onClick={() => {
              store.remove([name])
              close()
            }}
          >
            Delete
          </button>
        </>
      )}
    </Menu>
  )
}

import { useQuery } from "@tanstack/react-query"
import { useEffect, useMemo } from "react"
import { Link } from "react-router-dom"
import { toolsQuery } from "../api/queries"
import { useConnection } from "../app/Connection"
import { useTo } from "../app/Shell"
import type { Tool } from "../api/calcifer"
import { Icon } from "../ui/Icon"
import { useCanvasStore } from "./context"
import { modelFor, paletteEntries, withBuiltIns, type PaletteEntry } from "./palette"
import { useDragScroll } from "./dragScroll"
import "./ToolPanel.css"

/** A kind of box to drag out, or to click or press to place, holding the model the project's last such box has. */
function KindRow({ entry, place }: { entry: PaletteEntry; place(): void }) {
  const none = !entry.models.length
  const title = none ? `Nothing here makes ${entry.makes === "text" ? "text" : `${entry.makes}s`} yet: see More models` : `A new ${entry.label} box`
  return (
    <li
      className="tool"
      data-entry={entry.key}
      data-kind={entry.makes}
      role="button"
      tabIndex={none ? -1 : 0}
      aria-disabled={none || undefined}
      title={title}
      onClick={none ? undefined : place}
      onKeyDown={(event) => {
        if (none || (event.key !== "Enter" && event.key !== " ")) return
        event.preventDefault()
        place()
      }}
    >
      <b>{entry.label}</b>
    </li>
  )
}

/** Shared (non-project-local) tools from the last completed fetch, kept across project switches so the panel never flashes disabled. */
let lastSharedTools: Tool[] | undefined

/** The kinds of boxes: dragged onto the canvas, or placed at its middle by a click, Enter or Space. */
export function ToolPanel({ project, shut, setShut, onPlace }: { project: string | null; shut: boolean; setShut: (shut: boolean) => void; onPlace?: (tool: Tool) => void }) {
  const { client } = useConnection()
  const to = useTo()
  const store = useCanvasStore()
  const { data, error, isPlaceholderData } = useQuery(toolsQuery(client, "", project))
  useEffect(() => {
    if (data && !isPlaceholderData) lastSharedTools = data.tools.filter((tool) => !tool.local)
    store.addTools(withBuiltIns(data && !isPlaceholderData ? data.tools : []))
  }, [store, data, isPlaceholderData])
  const tools = data?.tools ?? (error ? undefined : lastSharedTools)
  const entries = useMemo(() => paletteEntries(tools ?? []), [tools])
  const toolOf = (entry: PaletteEntry) => {
    const tool = modelFor(entry, store.boxes())
    return tool && { ...tool, makes: entry.makes, fields: tool.kind_fields?.[entry.makes] ?? tool.fields }
  }
  const list = useDragScroll({
    lift(pressed) {
      const from = pressed.closest<HTMLElement>("li[data-entry]")
      const entry = entries.find((entry) => entry.key === from?.dataset.entry)
      const tool = entry && toolOf(entry)
      return from && tool ? { load: { tool }, from } : null
    },
  })
  if (shut) {
    return (
      <aside className="tools shut" aria-label="Tools">
        <button type="button" className="iconb" aria-label="Show the tools" title="Show the tools" onClick={() => setShut(false)}>
          <Icon name="forward" />
        </button>
      </aside>
    )
  }
  return (
    <aside className="tools" aria-label="Tools">
      <div className="row center">
        <button type="button" className="iconb" aria-label="Hide the tools" title="Hide the tools" onClick={() => setShut(true)}>
          <Icon name="back" />
        </button>
      </div>
      <div className="tool-shelf">
        <div ref={list} className={`tool-groups ${isPlaceholderData ? "stale" : ""}`}>
          <section data-palette="tools">
            {error ? <p className="warn">{error instanceof Error ? error.message : String(error)}</p> : null}
            <ul>{entries.map((entry) => <KindRow key={entry.key} entry={entry} place={() => { const tool = toolOf(entry); if (tool) onPlace?.(tool) }} />)}</ul>
          </section>
        </div>
        <div className="tool-panel-footer">
          <Link className="tool-install-link" to={`${to("packages")}?tab=browse`}>
            More models
          </Link>
        </div>
      </div>
    </aside>
  )
}

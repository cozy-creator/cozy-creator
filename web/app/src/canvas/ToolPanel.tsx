import { useQuery } from "@tanstack/react-query"
import { AnimatePresence, motion } from "framer-motion"
import { useEffect, useMemo, useState } from "react"
import { Link } from "react-router-dom"
import { toolsQuery } from "../api/queries"
import { useConnection } from "../app/Connection"
import { useTo } from "../app/Shell"
import type { Tool } from "../api/calcifer"
import { Icon } from "../ui/Icon"
import { ACCORDION_TRANSITION, EASE } from "../ui/motion"
import type { Load } from "./carry"
import type { Carried } from "./checkpoints"
import { useCanvasStore } from "./context"
import { modelLabel, paletteEntries, withBuiltIns, type Operation, type PaletteEntry } from "./palette"
import { useDragScroll } from "./dragScroll"
import { toolName } from "./shown"
import { carryingTool } from "./toolchange"
import "./ToolPanel.css"

/** `a` or `an` before a tool category label (handles vowel-initial words and acronyms like `LLM`). */
export function indefiniteArticle(label: string): "a" | "an" {
  const word = label.trim()
  if (/^[aeiou]/i.test(word)) return "an"
  if (/^[FHLMNRSX](?:[A-Z0-9]|$)/.test(word)) return "an"
  return "a"
}

/** A tool dragged out or clicked/activated to place on the canvas. */
const carryPost: Carried = {
  canvas: true,
  whyNot: (_name, view) => view?.asset && !view.placing ? null : "Drop a guidepost on a node or on open canvas.",
  put: (store, name) => store.addGuidepost(0, 0, name),
}

const toolLoad = (tool: Tool): Load => ({ tool, box: carryingTool(tool) })

/** A tool to drag out or click/activate to place, called `label`; its package, what it does and where it's from on hover. */
function ToolRow({ entry, tool, label, top, onPlace }: { entry: PaletteEntry; tool: Tool; label: string; top?: boolean; onPlace?: (tool: Tool) => void }) {
  const said = tool.package === "cozy" ? [entry.label] : [toolName(tool), tool.description]
  return (
    <li
      className="tool tool-implementation"
      data-entry={top ? entry.key : undefined}
      data-implementation=""
      data-tool={tool.id}
      data-tool-operation={entry.key}
      data-kind={tool.makes}
      role="button"
      tabIndex={0}
      title={[...said, tool.source && `From source: ${tool.source}`].filter(Boolean).join("\n")}
      onClick={() => onPlace?.(tool)}
      onKeyDown={(event) => {
        if (event.key !== "Enter" && event.key !== " ") return
        event.preventDefault()
        onPlace?.(tool)
      }}
    >
      <b>{label}</b>
    </li>
  )
}

/** An operation of several tools opens to them; one of a single tool is that tool, called what the operation is, with nothing to open (Paul, 11-16:
 *  "why do I have a video timeline tool, section, for just one node"); one of none says there's none. */
function ToolGroup({ entry, open, toggle, onPlace }: { entry: PaletteEntry; open: boolean; toggle(): void; onPlace?: (tool: Tool) => void }) {
  if (entry.variants.length === 1) return <ToolRow entry={entry} tool={entry.variants[0]} label={entry.label} top onPlace={onPlace} />
  return (
    <li className="tool-group" data-entry={entry.key} data-kind={entry.makes}>
      <button type="button" className="tool tool-category" data-operation={entry.key} data-kind={entry.makes} aria-expanded={open} aria-disabled={!entry.variants.length} disabled={!entry.variants.length} title={entry.variants.length ? `Choose ${indefiniteArticle(entry.label)} ${entry.label} tool` : `No ${entry.label} tool available`} onClick={toggle}>
        <b>{entry.label}</b>
        <motion.span className="tool-chevron" aria-hidden="true" animate={{ rotate: open ? 90 : 0 }} transition={{ duration: 0.2, ease: EASE }}>
          <Icon name="forward" />
        </motion.span>
      </button>
      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            key="implementations"
            className="tool-implementations-wrap"
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={ACCORDION_TRANSITION}
            style={{ overflow: "hidden" }}
          >
            <motion.ul
              className="tool-implementations"
              initial={{ y: -4 }}
              animate={{ y: 0 }}
              exit={{ y: -4 }}
              transition={{ duration: 0.18, ease: EASE }}
            >
              {entry.variants.map((tool) => <ToolRow key={tool.id} entry={entry} tool={tool} label={entry.labels.get(tool.id) ?? modelLabel(tool)} onPlace={onPlace} />)}
            </motion.ul>
          </motion.div>
        )}
      </AnimatePresence>
    </li>
  )
}

/** Drag a tool onto the canvas or a box, or click / press Enter or Space to place it at canvas center. */
export function ToolPanel({ project, shut, setShut, onPlace, onGuidepost }: { onGuidepost: () => void; project: string | null; shut: boolean; setShut: (shut: boolean) => void; onPlace?: (tool: Tool) => void }) {
  const { client } = useConnection()
  const to = useTo()
  const store = useCanvasStore()
  const [open, setOpen] = useState<Operation | null>(null)
  const { data, error, isPlaceholderData } = useQuery(toolsQuery(client, "", project))
  useEffect(() => {
    store.addTools(withBuiltIns(data && !isPlaceholderData ? data.tools : []))
  }, [store, data, isPlaceholderData])
  const tools = data?.tools
  const entries = useMemo(() => paletteEntries(tools ?? []), [tools])
  const list = useDragScroll({
    lift(pressed) {
      const post = pressed.closest<HTMLElement>("[data-add-guidepost]")
      if (post) return { load: { guidepost: true, box: carryPost }, from: post }
      const from = pressed.closest<HTMLElement>("li[data-implementation]")
      const entry = entries.find((entry) => entry.key === from?.dataset.toolOperation)
      const tool = entry?.variants.find((tool) => tool.id === from?.dataset.tool)
      return from && tool ? { load: toolLoad(tool), from } : null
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
            {project && <button className="tool guidepost-tool" type="button" data-add-guidepost="" title="Drag onto a node to attach, or onto the canvas to place" onClick={onGuidepost}>
              <span aria-hidden="true" /><b>Guidepost</b>
            </button>}
            <ul>{entries.map((entry) => <ToolGroup key={entry.key} entry={entry} open={open === entry.key} toggle={() => setOpen(open === entry.key ? null : entry.key)} onPlace={onPlace} />)}</ul>
          </section>
        </div>
        <div className="tool-panel-footer">
          <Link className="tool-install-link" to={`${to("packages")}?tab=browse`}>
            Install packages…
          </Link>
        </div>
      </div>
    </aside>
  )
}

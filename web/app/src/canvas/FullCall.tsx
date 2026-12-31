import { type ReactNode, useEffect, useId, useLayoutEffect, useRef } from "react"
import { Icon } from "../ui/Icon"
import { useSignal } from "../ui/signal"
import { useCanvasStore } from "./context"
import { CopyPromptButton } from "./CopyPromptButton"
import { useFocusLayer } from "./FocusFrame"
import type { CallRow, CallSection } from "./callParts"
import { Thumb } from "./Media"
import type { FocusReferenceItem } from "./referenceColumn"
import { SaidWords } from "./SaidWords"
import "./FullCall.css"

export interface CallState {
  says: string
  /** It's being written, or stands for older words. */
  is: "writing" | "old"
}

/** Rows of name and value. Nobody writes in them; a click keeps a value that nobody set (`onKeep`). */
export function CallRows({ rows, two, onKeep }: { rows: readonly CallRow[]; two?: boolean; onKeep?: (row: CallRow) => void }) {
  return (
    <dl className={`fc-rows ${two ? "two" : ""}`}>
      {rows.map((row) => (
        <div key={row.name} className="fc-row" data-param={row.name} data-by={row.by}>
          <dt>{row.label}</dt>
          <dd>
            {onKeep && row.keep !== undefined ? (
              <button type="button" className="fc-keep canvas-control" title={`Keep it at ${row.shown}`} onClick={() => onKeep(row)}>
                {row.shown}
              </button>
            ) : (
              <span title={onKeep && row.by === "person" ? "You set this" : undefined}>
                {onKeep && row.by === "person" && <Icon name="pin" />}
                {row.shown}
              </span>
            )}
          </dd>
        </div>
      ))}
    </dl>
  )
}

function CallReferences({ refs, act }: { refs: readonly FocusReferenceItem[]; act?: (item: FocusReferenceItem) => ReactNode }) {
  const store = useCanvasStore()
  if (!refs.length) return null
  return (
    <>
      <h4>References</h4>
      <ul className="fc-refs">
        {refs.map((item) => (
          <li key={item.key} data-out={item.skippedLabel ? "" : undefined}>
            <button type="button" className="canvas-control" disabled={!item.clickable} title={`Open ${item.targetName}`} onClick={() => store.ports.openHere(item.targetName)}>
              <span className="fc-pic">{item.sha256 && (item.kind === "image" || item.kind === "video") && <Thumb sha256={item.sha256} cardWidth={96} />}</span>
              <span>
                {item.displayName}
                {(item.skippedLabel || item.roleLabel) && <small>{item.skippedLabel ? "Left out" : item.roleLabel}</small>}
              </span>
            </button>
            {act?.(item)}
          </li>
        ))}
      </ul>
    </>
  )
}

/** The whole of what a model gets, made of the short words above it: its prompt as it's read, the references, and every parameter (cl-1927).
 *  To read and to copy. Shut, a few of its rows. */
export function FullCall({ name, title, state, prompt, sections, note, refs, act, rows, glance, onKeep, tools }: {
  name: string
  /** `for MiniMax H3`. */
  title: string
  state?: CallState
  /** As the model gets it: what's copied. */
  prompt?: string
  sections: readonly CallSection[]
  /** What stands there without a prompt. */
  note?: string
  refs: readonly FocusReferenceItem[]
  act?: (item: FocusReferenceItem) => ReactNode
  rows: readonly CallRow[]
  glance: readonly CallRow[]
  onKeep?: (row: CallRow) => void
  tools?: ReactNode
}) {
  const store = useCanvasStore()
  const open = useSignal(store.callOpen)
  const body = useId()
  const setCalls = useFocusLayer()?.setCalls
  useLayoutEffect(() => {
    setCalls?.(true)
    return () => setCalls?.(false)
  }, [setCalls])
  const read = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (read.current) read.current.scrollTop = 0
  }, [name, prompt])
  const first = [...sections].sort((a, b) => Number(b.main ?? false) - Number(a.main ?? false))
  return (
    <div className="full-call" data-full-call={name} data-open={open || undefined} data-state={state?.is}>
      <div className="fc-head">
        <button type="button" className="fc-toggle canvas-control" aria-expanded={open} aria-controls={body} onClick={() => store.callOpen.set(!open)}>
          <Icon name="forward" />
          <b>In full</b>
          <span className="muted">{title}</span>
        </button>
        {state && (
          <span className="fc-state" role="status">
            {state.says}
          </span>
        )}
        {open && tools}
        {open && prompt && <CopyPromptButton text={prompt} label="prompt in full" />}
      </div>
      {open ? (
        <div id={body} className="fc-body">
          <div ref={read} className="fc-read" tabIndex={0} role="group" aria-label="The prompt in full">
            {first.length ? (
              first.map((section, i) => (
                <section key={i}>
                  {section.heading && (
                    <h4>
                      {section.heading}
                      {section.copies && <CopyPromptButton text={section.text} label={section.heading.toLowerCase()} />}
                    </h4>
                  )}
                  {section.text.split(/\n+/).map((line, n) => (
                    <p key={n}>
                      <SaidWords name={name} words={line} />
                    </p>
                  ))}
                </section>
              ))
            ) : (
              <p className="muted">{note}</p>
            )}
          </div>
          <div className="fc-side" tabIndex={0} role="group" aria-label="References and parameters">
            <CallReferences refs={refs} act={act} />
            <CallRows rows={rows} onKeep={onKeep} />
          </div>
        </div>
      ) : (
        <CallRows rows={glance} two onKeep={onKeep} />
      )}
    </div>
  )
}

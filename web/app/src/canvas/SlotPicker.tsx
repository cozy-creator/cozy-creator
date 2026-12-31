import { type ReactNode, type RefObject, useEffect, useLayoutEffect, useRef, useState } from "react"
import { createPortal } from "react-dom"
import type { ToolField } from "../api/calcifer"
import type { Media } from "../types"
import { Icon, type IconName } from "../ui/Icon"
import type { NodeRecord } from "./CanvasStore"
import { carriedAt, carriedFile, LET_GO } from "./carry"
import { useCanvasStore } from "./context"
import { WANTED } from "./controls"
import { Thumb } from "./Media"
import { type AnchoredMenuPlacement, computeAnchoredMenuPlacement, mediaRefKey, projectMediaCandidates } from "./mediaPicker"
import { useClosesInPlace } from "./RenderOnNew"

const mediaOf = (field: ToolField): Media => (field.accept === "video" || field.accept === "audio" ? field.accept : "image")
export const wantedIn = (field: ToolField) => (field.accept === "file" ? "a file" : WANTED[mediaOf(field)])
export const mediaIcon = (field: ToolField): IconName => ({ image: "picture", video: "video", audio: "sound" } as const)[mediaOf(field)]

/** The take that's carried over `slot` of box `name`, by its mention. Let go on it, `take` gets it. */
export function useCarriedOver(slot: RefObject<HTMLElement | null>, name: string, take: (mention: string) => void): string | null {
  const store = useCanvasStore()
  const [over, setOver] = useState(false)
  useEffect(
    () =>
      carriedAt.subscribe(() => {
        const at = carriedAt.get()
        const rect = carriedFile.get() && at ? slot.current?.getBoundingClientRect() : undefined
        setOver(Boolean(at && rect && at.x >= rect.left && at.x <= rect.right && at.y >= rect.top && at.y <= rect.bottom))
      }),
    [slot],
  )
  useEffect(() => {
    const el = slot.current
    if (!el) return
    const heard = (event: Event) => {
      const mention = store.carriedVersion(name)
      if (!mention) return
      event.stopPropagation()
      setOver(false)
      take(mention)
    }
    el.addEventListener(LET_GO, heard)
    return () => el.removeEventListener(LET_GO, heard)
  })
  return over ? store.carriedVersion(name) : null
}

/** Opens what this project has for `field`, to pick from. Nothing where it has none. */
export function SlotPicker({ name, view, field, held, place, label, title, className, always, onPick, onDrop, children }: {
  name: string
  view: NodeRecord
  field: ToolField
  held: string[]
  place: string
  label: string
  title: string
  className: string
  /** There, but can't be opened, where there's nothing to pick. */
  always?: boolean
  onPick(mentions: string[]): void
  onDrop?(mention: string): void
  children: ReactNode
}) {
  const store = useCanvasStore()
  const wrap = useRef<HTMLSpanElement>(null)
  const button = useRef<HTMLButtonElement>(null)
  const menu = useRef<HTMLDivElement>(null)
  const [open, setOpen] = useState(false)
  const [at, setAt] = useState<AnchoredMenuPlacement | null>(null)
  useClosesInPlace(open, (element) => Boolean(wrap.current?.contains(element) || menu.current?.contains(element)), () => setOpen(false))
  useEffect(() => setOpen(false), [name, place])
  useLayoutEffect(() => {
    if (!open) {
      setAt(null)
      return
    }
    const update = () => {
      const rect = button.current?.getBoundingClientRect()
      if (rect) setAt(computeAnchoredMenuPlacement(rect, { width: window.innerWidth, height: window.innerHeight }))
    }
    update()
    window.addEventListener("resize", update)
    window.addEventListener("scroll", update, true)
    return () => {
      window.removeEventListener("resize", update)
      window.removeEventListener("scroll", update, true)
    }
  }, [open, held.length])
  const candidates = projectMediaCandidates({
    names: store.namesLike("", name),
    kindOf: (mention) => {
      const ref = store.mentionOf(mention, name)
      return !ref || ref.gone ? undefined : store.kindOf(mention, name)
    },
    fileOf: (mention) => store.fileOf(mention, name),
    accept: field.accept,
    selfAsset: view.asset,
    includeSelfVersion: !field.multiple,
  })
  if (!candidates.length && !always) return null
  const heldKeys = new Set(held.map((one) => mediaRefKey(one)))
  return (
    <span ref={wrap} className="slot-picker-wrap">
      <button
        ref={button}
        type="button"
        className={`${className} canvas-control`}
        data-slot-picker={place}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label={label}
        title={title}
        disabled={!candidates.length}
        onClick={() => setOpen((was) => !was)}
      >
        {children}
      </button>
      {open &&
        at &&
        createPortal(
          <div
            ref={menu}
            className="slot-picker-menu canvas-control"
            style={{ left: at.left, ...(at.bottom !== undefined ? { bottom: at.bottom } : { top: at.top }), maxHeight: at.maxHeight }}
            role="listbox"
            aria-label={`Choose ${field.label.toLowerCase()}`}
            aria-multiselectable={field.multiple || undefined}
            onPointerDown={(event) => event.stopPropagation()}
            onClick={(event) => event.stopPropagation()}
          >
            {candidates.map((candidate) => {
              const selected = heldKeys.has(mediaRefKey(candidate.mention))
              return (
                <button
                  key={candidate.mention}
                  type="button"
                  role="option"
                  aria-selected={selected}
                  data-slot-option={candidate.mention}
                  className={`slot-picker-option canvas-control ${selected ? "selected" : ""}`}
                  onClick={() => {
                    if (field.multiple && selected) return onDrop?.(candidate.mention)
                    onPick([candidate.mention])
                    if (!field.multiple) setOpen(false)
                  }}
                >
                  <span className="slot-picker-thumb" aria-hidden="true">
                    {candidate.sha256 ? <Thumb sha256={candidate.sha256} cardWidth={64} /> : <Icon name={mediaIcon(field)} />}
                  </span>
                  <span className="slot-picker-name">{candidate.label}</span>
                  {selected && (
                    <span className="slot-picker-check" aria-hidden="true">
                      <Icon name="check" />
                    </span>
                  )}
                </button>
              )
            })}
          </div>,
          document.body,
        )}
    </span>
  )
}

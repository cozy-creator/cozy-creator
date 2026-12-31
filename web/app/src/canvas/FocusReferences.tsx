import { memo, type ReactNode } from "react"
import { Icon, type IconName } from "../ui/Icon"
import { useCanvasStore, useElement } from "./context"
import { Thumb } from "./Media"
import type { FocusReferenceItem, ReferenceMediaKind } from "./referenceColumn"

const KIND_ICON: Record<ReferenceMediaKind, IconName> = {
  image: "picture",
  video: "video",
  audio: "sound",
  text: "edit",
  file: "package",
}

/** A use of its own, as a sign: an ordinary reference has none. */
function signOf(item: FocusReferenceItem): IconName | null {
  if (item.role === "edit") return "edit"
  if (!item.roleLabel || item.roleLabel === "Ref") return null
  if (item.role === "slot") return /style/i.test(item.roleLabel) ? "brush" : /first/i.test(item.roleLabel) ? "first" : /last/i.test(item.roleLabel) ? "last" : "touch"
  return item.roleLabel === "Clip" ? "split" : "orbit"
}

const FocusReferenceRow = memo(function FocusReferenceRow({ item, signs, remove }: { item: FocusReferenceItem; signs?: boolean; remove?: (mention: string) => void }) {
  const store = useCanvasStore()
  // Subscribe to target element updates so live renders/renames refresh the reference tile immediately.
  useElement(item.targetName)

  const mediaIcon = KIND_ICON[item.kind]
  const badgeText = item.roleLabel && item.roleLabel.toLowerCase() !== item.kindLabel.toLowerCase()
    ? `${item.roleLabel} · ${item.kindLabel}`
    : item.kindLabel

  const titleParts = [item.displayName, badgeText]
  if (item.missing) titleParts.push("Missing asset")
  else if (item.unused) titleParts.push(item.unused)
  else if (item.skippedLabel) titleParts.push(`${item.skippedLabel} by prompt enhancer`)
  else if (item.making) titleParts.push("Generating")
  if (item.clickable) titleParts.push("Click to inspect in Focus")

  const hasThumb = Boolean(item.sha256 && (item.kind === "image" || item.kind === "video" || item.kind === "audio"))
  const showKindBadge = !hasThumb
  const hasAnyBadge = Boolean(
    (!signs && (item.roleLabel || showKindBadge)) ||
      item.making ||
      item.missing ||
      (!item.missing && item.unused) ||
      (!item.missing && !item.unused && item.skippedLabel),
  )

  const content = (
    <>
      <span className={`focus-ref-thumb ${item.making ? "is-making" : ""} ${item.missing ? "is-missing" : ""}`} aria-hidden="true">
        <span className="focus-ref-glyph">
          <Icon name={mediaIcon} />
        </span>
        {item.sha256 && (item.kind === "image" || item.kind === "video") && (
          <Thumb sha256={item.sha256} cardWidth={112} />
        )}
        {item.sha256 && item.kind === "audio" && (
          <Thumb sha256={item.sha256} cardWidth={112} wave className="focus-ref-wave" />
        )}
        {item.kind === "video" && item.sha256 && (
          <span className="focus-ref-video-dot">
            <Icon name="play" />
          </span>
        )}
        {signs && signOf(item) && (
          <span className="focus-ref-sign">
            <Icon name={signOf(item)!} />
          </span>
        )}
      </span>
      <span className="focus-ref-meta">
        <span className="focus-ref-name">{item.displayName}</span>
        {signs && item.roleLabel && <span className="sr-only">{item.roleLabel}</span>}
        {item.snippet && <span className="focus-ref-snippet">{item.snippet}</span>}
        {hasAnyBadge && (
          <span className="focus-ref-badges">
            {!signs && item.roleLabel && (
              <span className={`focus-ref-badge role ${item.role === "edit" ? "is-edit" : item.role === "slot" ? "is-slot" : ""}`}>
                {item.roleLabel}
              </span>
            )}
            {!signs && showKindBadge && <span className="focus-ref-badge kind">{item.kindLabel}</span>}
            {item.making && <span className="focus-ref-badge state making">Making</span>}
            {item.missing && <span className="focus-ref-badge state missing">Missing</span>}
            {!item.missing && item.unused && <span className="focus-ref-badge state unused">Unused</span>}
            {!item.missing && !item.unused && item.skippedLabel && (
              <span className="focus-ref-badge state skipped" data-ref-skipped="true">
                {item.skippedLabel}
              </span>
            )}
          </span>
        )}
      </span>
    </>
  )

  return (
    <li
      className={`focus-ref-row ${item.missing ? "is-missing" : ""} ${item.unused ? "is-unused" : ""} ${item.skippedLabel ? "is-skipped" : ""}`}
      data-ref-name={item.targetName}
      data-ref-kind={item.kind}
      data-ref-role={item.role}
      data-ref-mention={item.mention}
    >
      {item.clickable ? (
        <button
          type="button"
          className="focus-ref-card canvas-control"
          title={titleParts.join(" — ")}
          onClick={(event) => {
            event.stopPropagation()
            store.ports.openHere(item.targetName)
          }}
        >
          {content}
        </button>
      ) : (
        <div className="focus-ref-card static" title={titleParts.join(" — ")}>
          {content}
        </div>
      )}
      {remove && <button type="button" className="iconb" aria-label={`Remove ${item.displayName} from references`} onClick={() => remove(item.mention)}><Icon name="close" /></button>}
    </li>
  )
})

/**
 * Dedicated vertical column to the left of the Focus card displaying every non-edit reference
 * asset (`<name>`, `<name.N>`, `<slot:name>`, `<ref:name>`). Hidden cleanly when 0 exist.
 */
export function FocusReferences({ refs, signs, children, remove }: { refs: FocusReferenceItem[]; /** A use of its own is a sign on its picture, not a word. */ signs?: boolean; children?: ReactNode; remove?: (mention: string) => void }) {
  if (!refs.length && !children) return null
  return (
    <aside
      className="focus-references canvas-control"
      aria-label="Reference assets"
      data-ref-count={refs.length}
    >
      <div className="focus-references-head">
        <span className="focus-references-title">References</span>
        {refs.length > 1 && <span className="focus-references-count">{refs.length}</span>}
      </div>
      <ul className="focus-references-list">
        {refs.map((item) => (
          <FocusReferenceRow key={item.key} item={item} signs={signs} remove={remove} />
        ))}
      </ul>
      {children}
    </aside>
  )
}

// Declarative canvas keyboard shortcut dispatch table and clipboard copy/paste handlers (#4650 §3.1).
import { type RefObject, useEffect, useRef } from "react"
import type { Client } from "../../api/client"
import { isFormControl, isTextInput } from "../../ui/press"
import type { Board } from "../board/Board"
import type { CanvasStore } from "../CanvasStore"
import { isEdit } from "../controls"
import { importRaws } from "../character/edit"
import { copyBoxes, ownCopy } from "../copy"
import { isFocusedRenameShortcut } from "../focusedRename"
import { inMemory } from "../pageFiles"
import type { Placer } from "../place"
import { isDraftMode, shownOf, takeScope, viewedFailedVersion, watched } from "../shown"
import { projectNodeTakes } from "../takeOrder"
import { isVideoTimelineNode } from "../timeline/opens"

export interface UseCanvasShortcutsOptions {
  active: boolean
  comparing: boolean
  store: CanvasStore
  client: Client
  flow: Board
  placer: Placer
  pointer: RefObject<{ x: number; y: number } | null>
  visibleCentre: () => { x: number; y: number }
  chosen: () => string[]
  selectOnly: (names: string[]) => void
  isHoming: () => boolean
  leaveHere: () => void
  zoomTo: (zoom: number) => void
  zoomBy: (by: 1 | -1) => void
  fit: () => void
  fitSelected: () => void
}

interface ShortcutContext {
  readonly event: KeyboardEvent
  readonly command: boolean
  readonly letter: string
  readonly here: string | undefined
  readonly typingTarget: boolean
  readonly wordsTarget: boolean
  readonly transitioning: boolean
  readonly store: CanvasStore
  readonly flow: Board
  readonly chosen: () => string[]
  readonly leaveHere: () => void
  readonly zoomTo: (zoom: number) => void
  readonly zoomBy: (by: 1 | -1) => void
  readonly fit: () => void
  readonly fitSelected: () => void
  readonly stepTakes: (name: string, event: KeyboardEvent) => boolean
}

interface ShortcutEntry {
  readonly id: string
  /** Permitted while gliding into or back from Focus (e.g. Escape to cancel Focus entry). */
  readonly allowWhileTransitioning?: boolean
  /** Permitted when focus is inside a form control/input (entry applies its own narrower guard). */
  readonly allowWhileTyping?: boolean
  readonly match: (ctx: ShortcutContext) => boolean
  /** Return `false` only if the event was not handled and dispatch should continue. */
  readonly run: (ctx: ShortcutContext) => boolean | void
}

/** Single guard predicate applied to every declarative shortcut entry. */
function shortcutContext(entry: ShortcutEntry, ctx: ShortcutContext): boolean {
  if (ctx.event.defaultPrevented) return false
  if (ctx.transitioning && !entry.allowWhileTransitioning) return false
  if (ctx.typingTarget && !entry.allowWhileTyping) return false
  return entry.match(ctx)
}

/** Delete in Focus takes out what's looked at, a take or a draft, and leaves the box: true. False for a box that has nothing else, which goes itself. */
function takeOut(store: CanvasStore, name: string, held: boolean): boolean {
  const view = store.get(name)
  if (!view || store.chatOf(name)) return held
  // The key held down takes out one, not the row.
  if (held || watched(view)) return true
  const draft = isDraftMode(view) ? store.activeDraftIdOf(name) : null
  if (draft && projectNodeTakes(view, store.draftTakesOf(name)).items.length > 1) {
    store.discardDraftTake(name, draft)
    return true
  }
  const number = isDraftMode(view) ? undefined : (shownOf(view) ?? viewedFailedVersion(view))?.number
  if (number === undefined) return false
  store.discardTake(name, number)
  return true
}

const SHORTCUTS: readonly ShortcutEntry[] = [
  {
    id: "escape-focus",
    allowWhileTransitioning: true,
    allowWhileTyping: true,
    // Bubbling up to here: a name field or the names offered in a text has taken its own Esc, and a menu goes first.
    match: (ctx) =>
      ctx.event.key === "Escape" &&
      Boolean(ctx.here) &&
      !ctx.store.menu.get() &&
      ctx.store.get(ctx.here!)?.ui.draftName === undefined,
    run: (ctx) => {
      ctx.leaveHere()
    },
  },
  {
    id: "undo-redo",
    allowWhileTyping: true,
    // Undo and redo are the project's, but in a field with words in it, which keeps its own.
    match: (ctx) => ctx.command && !ctx.event.altKey && (ctx.letter === "z" || ctx.letter === "y") && !ctx.wordsTarget,
    run: (ctx) => {
      ctx.event.preventDefault()
      if (ctx.letter === "y" || ctx.event.shiftKey) ctx.store.redo()
      else ctx.store.undo()
    },
  },
  {
    id: "video-focus-tab-mod",
    allowWhileTyping: true,
    // Mod+` flips Video <-> Chat even when typing inside a shot script or director composer (`cl-1847` §1.1).
    // Plain Tab is intentionally NOT hijacked globally so standard keyboard focus navigation stays intact.
    match: (ctx) => {
      if (!ctx.here || !ctx.command || ctx.event.altKey) return false
      if (ctx.event.code !== "Backquote" && ctx.event.key !== "`") return false
      return isVideoTimelineNode(ctx.store.get(ctx.here))
    },
    run: (ctx) => {
      const rec = ctx.store.get(ctx.here!)
      if (!rec) return false
      ctx.event.preventDefault()
      const nextTab = (rec.ui.focusTab ?? "video") === "video" ? "chat" : "video"
      ctx.store.setFocusTab(ctx.here!, nextTab)
    },
  },
  {
    id: "focused-rename",
    match: (ctx) => Boolean(ctx.here) && isFocusedRenameShortcut(ctx.event),
    run: (ctx) => {
      ctx.event.preventDefault()
      ctx.store.openName(ctx.here!)
    },
  },
  {
    id: "step-takes",
    match: (ctx) => Boolean(ctx.here) && ["ArrowLeft", "ArrowRight", "Enter"].includes(ctx.event.key),
    run: (ctx) => ctx.stepTakes(ctx.here!, ctx.event),
  },
  {
    id: "escape-canvas",
    match: (ctx) => ctx.event.key === "Escape",
    run: (ctx) => {
      ctx.store.menu.set(null)
      ctx.flow.replaceNodes(ctx.flow.getNodes().map((node) => (node.selected ? { ...node, selected: false } : node)))
    },
  },
  {
    id: "delete-or-backspace",
    // What's selected goes, with Undo; inside Focus require Delete or Cmd/Ctrl+Backspace so an accidental Backspace deletes nothing.
    // Open, a Timeline never goes by a key: there it's its clips or shots that are deleted, wherever the keys are.
    match: (ctx) =>
      (ctx.event.key === "Delete" || (ctx.event.key === "Backspace" && (ctx.here ? ctx.command : !ctx.command))) &&
      !(ctx.here && (isEdit(ctx.store.get(ctx.here)?.asset) || isVideoTimelineNode(ctx.store.get(ctx.here)))),
    run: (ctx) => {
      const names = ctx.here ? [ctx.here] : ctx.chosen()
      if (!names.length) return
      ctx.event.preventDefault()
      if (ctx.here && takeOut(ctx.store, ctx.here, ctx.event.repeat)) return
      if (ctx.here) ctx.leaveHere()
      ctx.store.remove(names)
    },
  },
  {
    id: "duplicate",
    // Duplicate, as in Figma, and never the browser's bookmark: what's selected, else the box worked on.
    match: (ctx) => ctx.command && !ctx.event.altKey && !ctx.event.shiftKey && ctx.letter === "d",
    run: (ctx) => {
      ctx.event.preventDefault()
      ctx.store.ports.duplicate(ctx.here ? [ctx.here] : ctx.chosen())
    },
  },
  {
    id: "select-all",
    match: (ctx) => ctx.command && ctx.letter === "a",
    run: (ctx) => {
      ctx.event.preventDefault()
      ctx.flow.replaceNodes(ctx.flow.getNodes().map((node) => ({ ...node, selected: true })))
    },
  },
  {
    id: "zoom-100",
    match: (ctx) =>
      (ctx.command && ctx.event.key === "0") || (!ctx.command && ctx.event.shiftKey && ctx.event.code === "Digit0"),
    run: (ctx) => {
      ctx.event.preventDefault()
      ctx.zoomTo(1)
    },
  },
  {
    id: "zoom-in",
    match: (ctx) => ctx.event.key === "=" || ctx.event.key === "+",
    run: (ctx) => {
      ctx.event.preventDefault()
      ctx.zoomBy(1)
    },
  },
  {
    id: "zoom-out",
    match: (ctx) => ctx.event.key === "-" || ctx.event.key === "_",
    run: (ctx) => {
      ctx.event.preventDefault()
      ctx.zoomBy(-1)
    },
  },
  {
    id: "zoom-fit",
    match: (ctx) =>
      !ctx.command &&
      ((ctx.event.key === "f" && !ctx.event.altKey && !ctx.event.shiftKey && !ctx.store.focusedName.get()) ||
        (ctx.event.shiftKey && ctx.event.code === "Digit1")),
    run: (ctx) => {
      ctx.fit()
    },
  },
  {
    id: "zoom-fit-selected",
    match: (ctx) => !ctx.command && ctx.event.shiftKey && ctx.event.code === "Digit2",
    run: (ctx) => {
      ctx.fitSelected()
    },
  },
]

export function useCanvasShortcuts(options: UseCanvasShortcutsOptions): void {
  const { active, comparing } = options
  const latest = useRef(options)
  latest.current = options
  const scrollRaf = useRef(0)

  useEffect(() => {
    if (!active || comparing) return

    /** On a box's picture, the arrows walk its row one take at a time, and Enter approves the one showing, or unapproves it. */
    const stepTakes = (name: string, event: KeyboardEvent): boolean => {
      const { store } = latest.current
      const view = store.get(name)
      const asset = view?.asset
      if (
        !view ||
        !asset ||
        isDraftMode(view) ||
        isVideoTimelineNode(view) ||
        store.chatOf(name) ||
        event.target instanceof HTMLSelectElement ||
        !["ArrowLeft", "ArrowRight", "Enter"].includes(event.key)
      ) {
        return false
      }
      // Arrow keys on Look tabs switch Looks; Enter on a focused control presses it (cl-1053).
      if (
        (event.key === "ArrowLeft" || event.key === "ArrowRight") &&
        event.target instanceof Element &&
        event.target.closest("[role=tab]")
      ) {
        return false
      }
      if (
        event.key === "Enter" &&
        event.target instanceof Element &&
        event.target.closest("button, a[href], [role=button], [role=menuitem], [role=option], [role=tab]")
      ) {
        return false
      }
      // Right is the newer take, whatever it's a take of.
      const row = takeScope(view).versions
      const currentNumber = shownOf(view)?.number ?? viewedFailedVersion(view)?.number
      const at = row.findIndex((version) => version.number === currentNumber)
      if (at < 0) return false
      event.preventDefault()
      if (event.key === "Enter") {
        if (row[at].failure) return true
        if (asset.kind === "image" && !asset.fields?.character) store.beginImageEdit(name)
        else store.toggleApproved(name, row[at].number)
        return true
      }
      const next = row[at + (event.key === "ArrowLeft" ? -1 : 1)]
      if (next) {
        store.pickTake(name, next.number)
        cancelAnimationFrame(scrollRaf.current)
        scrollRaf.current = requestAnimationFrame(() => {
          scrollRaf.current = 0
          document.querySelector(".card.here .take.on")?.scrollIntoView({ block: "nearest", inline: "nearest" })
        })
      }
      return true
    }

    const onKeyDown = (event: KeyboardEvent) => {
      const cur = latest.current
      const ctx: ShortcutContext = {
        event,
        command: event.metaKey || event.ctrlKey,
        letter: event.key.toLowerCase(),
        here: cur.store.inPlace?.name,
        typingTarget: isFormControl(event.target),
        wordsTarget: isTextInput(event.target),
        transitioning: Boolean(cur.store.focusEntering.get() || cur.isHoming()),
        store: cur.store,
        flow: cur.flow,
        chosen: cur.chosen,
        leaveHere: cur.leaveHere,
        zoomTo: cur.zoomTo,
        zoomBy: cur.zoomBy,
        fit: cur.fit,
        fitSelected: cur.fitSelected,
        stepTakes,
      }
      for (const entry of SHORTCUTS) {
        if (!shortcutContext(entry, ctx)) continue
        if (entry.run(ctx) !== false) return
      }
    }

    // A text copies and pastes its own, and so does any selection of words on the page.
    // A paste into review must never add a version to the underlying focused image (guarded by `comparing`).
    const onCopy = (event: ClipboardEvent) => {
      if (isFormControl(event.target) || !event.clipboardData || !document.getSelection()?.isCollapsed) return
      const { store, client, chosen } = latest.current
      const here = store.inPlace?.name
      if (copyBoxes(store, client, here ? [here] : chosen(), event.clipboardData)) event.preventDefault()
    }

    const onPaste = (event: ClipboardEvent) => {
      const data = event.clipboardData
      if (isFormControl(event.target) || !data) return
      const { store, flow, placer, pointer, visibleCentre, selectOnly } = latest.current
      const own = ownCopy(store, data)
      if (own?.length === 0) return event.preventDefault()
      const files = [...data.files].filter((file) => file.type.startsWith("image/"))
      if (!own && !files.length) return
      event.preventDefault()
      for (const file of files) inMemory.add(file)
      const here = store.inPlace?.name
      const hereView = here ? store.get(here) : undefined
      const hereChar = Boolean(hereView?.asset?.fields?.character)
      // On a picture with no tool, a picture is its next version; on a Character, a pasted image adds a raw photo.
      const joins = here && store.joins(here) && !store.get(here)?.ui.hereWords ? here : null
      // At the pointer when it's on the canvas, else beside what was copied, as in Figma.
      const point = pointer.current ? flow.screenToWorld(pointer.current) : null
      const one = own?.length === 1 ? own[0] : null
      if (here && hereChar && one && "file" in one && one.file.from !== here) store.takePicture(here, one.file)
      else if (hereView && hereChar && !own && files.length) importRaws(store, hereView, files)
      else if (joins && one && "file" in one && one.file.from !== joins) store.takePicture(joins, one.file)
      else if (own) selectOnly(placer.paste(own, point))
      else if (joins) placer.join(files, joins)
      else placer.pasteFiles(files, point ?? visibleCentre())
    }

    window.addEventListener("keydown", onKeyDown)
    window.addEventListener("copy", onCopy)
    window.addEventListener("paste", onPaste)
    return () => {
      window.removeEventListener("keydown", onKeyDown)
      window.removeEventListener("copy", onCopy)
      window.removeEventListener("paste", onPaste)
      cancelAnimationFrame(scrollRaf.current)
      scrollRaf.current = 0
    }
  }, [active, comparing])
}

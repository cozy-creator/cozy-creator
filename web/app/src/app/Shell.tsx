import { useQuery, useQueryClient } from "@tanstack/react-query"
import { AnimatePresence, m, useIsPresent } from "framer-motion"
import { Fragment, type ReactNode, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react"
import { flushSync } from "react-dom"
import { Link, useLocation, useMatches, useNavigate, useOutlet } from "react-router-dom"
import { TRIES } from "../api/client"
import { DrawerFrame } from "../panels/Drawer"
import { applyVaultLock, beginProjectLock, canLockVault, endProjectLock, isProjectLocking, lockingProjects, ProjectLocked, sayEnded, vaultKey, vaultQuery } from "../panels/ProjectVault"
import { protectProjectView, privateProject } from "./view"
import { Here } from "../ui/Here"
import { here } from "../ui/inPlace"
import { noteProject } from "../ui/notes"
import { appearanceQuery, projectQuery, projectsQuery, projectViewQuery } from "../api/queries"
import { CanvasHost } from "../canvas/CanvasHost"
import { warningsOf } from "../canvas/graph"
import { noHash } from "../canvas/text"
import { MachineTabs } from "../panels/machines/MachineTabs"
import { RunsLink } from "../panels/runs/RunsLink"
import type { KnownProject, ProjectWarning } from "../api/calcifer"
import type { Project } from "../types"
import { baseName, ProjectCreate } from "../panels/ProjectCreate"
import { asked, askNew, type Come, giveUp, newFolder } from "./making"
import { Icon } from "../ui/Icon"
import logo from "../ui/logo.png"
import { DRAWER_TRANSITION, POPOVER_TRANSITION } from "../ui/motion"
import { Notes } from "../ui/NoteList"
import { pressBeganOutside } from "../ui/press"
import { tabShown, useSignal } from "../ui/signal"
import { shown as lookShown, showAppearance } from "../ui/theme"
import { useConnection } from "./Connection"
import { useCoveredTyping } from "./coveredTyping"
import { reloadWhenSafe, useReloadHold } from "./reload"
import { useUpdateEnds } from "../panels/library/updating"
import { order as rentalOrder } from "../panels/machines/order"
import { goneKey, projectPath, ProjectReadableProvider, rememberProject, useProjectId, useTo } from "./project"
import { opened, useByUse } from "./projectUse"
export { useProjectId, useTo } from "./project"

const selectProjectTabs = (state: Project) => ({ path: state.path, ofProject: warningsOf(state).ofProject })
const selectProjectAppearance = (state: Project) => state.appearance ?? null
const selectProjectLoaded = () => true

/** A few tries in, it isn't a blip. Nothing restarts Calcifer on Windows, and starting Cozy again does anywhere. */
const SAYS_HOW = 5
/** How long before an unlock's deadline its status is asked again. */
const EXPIRY_ASK_MS = 2000

/** Whether Calcifer answers, and what's waiting for it: said, and nothing waits on it. Gone once all of it is saved. A new build of Cozy
 *  says nothing: the page reloads itself when nothing would be lost (`reloadWhenSafe`). */
function Connectivity() {
  const { stream, attempt, bridge, outbox } = useConnection()
  const health = useSignal(stream.health)
  const trying = useSignal(attempt)
  const owed = useSignal(outbox.owed)
  const version = useSignal(bridge.newVersion)
  const paidOrder = useSignal(rentalOrder)
  // Keep auto-reload held across the whole tab while a rental order is in-flight or uncertain, even if the drawer is closed.
  useReloadHold(paidOrder.state === "quoting" || paidOrder.state === "placing" || paidOrder.state === "uncertain")
  useUpdateEnds()
  useEffect(() => {
    if (version) reloadWhenSafe(outbox)
  }, [version, outbox])
  const changes = `${owed.count} ${owed.count === 1 ? "change" : "changes"}`
  return (
    <>
      {health.state === "reconnecting" ? (
        <span className="pill warn" role="status">
          Cozy is offline{owed.count > 0 && `, ${changes} waiting`}
          {health.attempt >= SAYS_HOW && <>. Start it with <code>cozy open</code></>}
        </span>
      ) : owed.count > 0 && owed.slow ? (
        <span className="pill warn" role="status">
          {owed.held ? `Can't save: ${noHash(owed.held)} ${changes} waiting` : `Saving ${changes}…`}
        </span>
      ) : (
        trying > 0 && <span className="pill warn">Trying again, attempt {trying}/{TRIES}{owed.count > 0 && `, ${changes} waiting`}</span>
      )}
    </>
  )
}

/** The first `count`, with the open project in the last place if it isn't one of them. */
function tabsOf(order: KnownProject[], id: string | null, count: number): KnownProject[] {
  const shown = order.slice(0, Math.max(count, 1))
  const open = order.find((row) => row.id === id)
  if (open && !shown.includes(open)) shown[shown.length - 1] = open
  return shown
}

/** Project-level warnings in the top bar: focusable button that opens a readable panel on click, keyboard, or touch (B5). */
function ProjectWarnings({ project, warnings }: { project: string | null; warnings: ProjectWarning[] }) {
  const { client } = useConnection()
  const [open, setOpen] = useState(false)
  const wrap = useRef<HTMLDivElement>(null)
  const trigger = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    if (!warnings.length) setOpen(false)
  }, [warnings.length])
  useEffect(() => {
    if (!open) return
    const away = (event: Event) => {
      if (!wrap.current?.contains(event.target as globalThis.Node)) setOpen(false)
    }
    const key = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return
      event.preventDefault()
      event.stopPropagation()
      setOpen(false)
      trigger.current?.focus({ preventScroll: true })
    }
    window.addEventListener("pointerdown", away)
    window.addEventListener("keydown", key, true)
    return () => {
      window.removeEventListener("pointerdown", away)
      window.removeEventListener("keydown", key, true)
    }
  }, [open])
  if (!warnings.length) return null
  const summary = noHash(warnings.map((warning) => warning.message).join("\n"))
  const label = `${warnings.length} project ${warnings.length === 1 ? "warning" : "warnings"}`
  return (
    <div className="project-warnings" ref={wrap}>
      <button
        ref={trigger}
        type="button"
        className="iconb warned project-warnings-btn"
        aria-label={label}
        aria-expanded={open}
        aria-haspopup="dialog"
        title={summary}
        onClick={() => setOpen((was) => !was)}
      >
        <Icon name="warning" />
      </button>
      {open && (
        <div className="project-warnings-panel" role="dialog" aria-label="Project warnings">
          <ul>
            {warnings.map(({ message, id }) => (
              <li key={message}>
                {noHash(message)}
                {project && id && (
                  <button type="button" className="tb" onClick={() => void client.dismissWarning(project, id).catch((error) => here("Couldn't dismiss the warning", error))}>
                    Dismiss
                  </button>
                )}
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}

/** As many tabs as fit their room, the rest behind "N more", and what's said beside them. The room is the bar's free space, whatever its
 *  tabs, so a refit moves nothing it watches. What it holds changing refits it in that frame; its room changing, by the next. A hidden copy
 *  of every tab says what each takes. */
function ProjectTabs({ id, folder, readable, children }: { id: string | null; folder?: string; readable: boolean; children: ReactNode }) {
  const { client, stream } = useConnection()
  const to = useTo()
  const navigate = useNavigate()
  const { data: heldProject } = useQuery({
    ...projectQuery(client, stream, id ?? ""),
    enabled: Boolean(id) && readable,
    select: selectProjectTabs,
  })
  const data = readable ? heldProject : undefined
  const { data: list, isPending: projectsPending } = useQuery(projectsQuery(client))
  const queries = useQueryClient()
  const making = useSignal(asked)
  const naming = useSignal(newFolder)
  // A tab opens its project at once: its address is known from the list, so the page never waits on it, blank (cl-980).
  useEffect(() => {
    for (const row of list?.projects ?? []) {
      rememberProject(queries, row)
      // It's back.
      if (!row.away && queries.getQueryData(goneKey(row.id))) {
        queries.removeQueries({ queryKey: goneKey(row.id), exact: true })
        void queries.invalidateQueries({ queryKey: ["project", row.id] })
        void queries.invalidateQueries({ queryKey: ["canvas", row.id] })
      }
    }
  }, [list, queries])
  const [count, setCount] = useState(Number.POSITIVE_INFINITY)
  // One that isn't reachable has no tab, unless it's the one shown.
  const order = useByUse(list?.projects ?? []).filter((row) => !row.away || row.id === id)
  const room = useRef<HTMLDivElement>(null)
  const strip = useRef<HTMLElement>(null)
  const beside = useRef<HTMLSpanElement>(null)
  const sizes = useRef<HTMLDivElement>(null)
  const tabs = tabsOf(order, id, count)
  const hidden = order.filter((row) => !tabs.includes(row))
  const saidOfFile = data?.ofProject ?? []
  const name = baseName(data?.path ?? folder ?? "") || undefined
  // The open project before the list has it; at `/`, the one being made, its folder's name as it's typed, at once, until the list has it; else none.
  const lone = order.some((row) => (id ? row.id === id : row.path === naming)) ? null : id ? (name ?? "…") : making ? (baseName(naming) || "untitled") : null
  const named = `${id} ${lone} ${order.map((row) => `${row.id}:${row.name}`).join(" ")}`
  const fit = useRef(() => count)

  useLayoutEffect(() => {
    fit.current = () => {
      const [area, held, said, ghost] = [room.current, strip.current, beside.current, sizes.current]
      if (!area || !held || !said || !ghost) return count
      const style = getComputedStyle(held)
      const space = Math.min(
        area.getBoundingClientRect().width - said.getBoundingClientRect().width - (Number.parseFloat(getComputedStyle(area).columnGap) || 0),
        Number.parseFloat(style.maxWidth) || Number.POSITIVE_INFINITY,
      )
      const gap = Number.parseFloat(style.columnGap) || 0
      const widths = [...ghost.children].map((child) => child.getBoundingClientRect().width)
      const alone = lone === null ? [] : [widths.pop() ?? 0]
      const add = widths.pop() ?? 0
      const more = widths.pop() ?? 0
      const width = new Map(order.map((row, at) => [row, widths[at]]))
      const fits = (n: number) => {
        const shown = tabsOf(order, id, n)
        const items = [...shown.map((row) => width.get(row) ?? 0), ...alone, ...(shown.length < order.length ? [more] : []), add]
        return Number.parseFloat(style.paddingLeft) + Number.parseFloat(style.paddingRight) + items.reduce((sum, each) => sum + each + gap, -gap) <= space
      }
      if (fits(order.length)) return order.length
      let n = 1
      while (n < order.length - 1 && fits(n + 1)) n++
      return n
    }
  })
  useLayoutEffect(() => {
    if (!projectsPending) setCount(fit.current())
  }, [named, projectsPending])
  // A size changed from outside (the window, the bar, the fonts, a word beside them) refits at the next frame, never inside the observer: a
  // render there takes in whatever else is waiting (a project just listed grows the hidden copy it watches), and WebKit says the loop (cl-973).
  useLayoutEffect(() => {
    let frame = 0
    const watch = new ResizeObserver(() => {
      cancelAnimationFrame(frame)
      frame = requestAnimationFrame(() => flushSync(() => setCount(fit.current())))
    })
    for (const held of [room.current, beside.current, sizes.current]) if (held) watch.observe(held)
    return () => {
      cancelAnimationFrame(frame)
      watch.disconnect()
    }
  }, [])

  return (
    <div className="ptabs-room" ref={room}>
      {!projectsPending && (
        <nav className="ptabs" aria-label="Projects" ref={strip}>
          {tabs.map((tab) => (
            // The open project's name opens Projects (web-ui.md §1); + makes a new one (Paul, 11-16).
            <Link
              key={tab.id}
              className={`ptab ${tab.id === id ? "on" : ""}`}
              to={projectPath(tab)}
              title={tab.id === id ? `${tab.path}\nClick to see all projects` : tab.path}
              aria-current={tab.id === id ? "page" : undefined}
              onClick={(event) => {
                if (tab.id !== id) return
                event.preventDefault()
                navigate(to("projects"))
              }}
            >
              {tab.name}
            </Link>
          ))}
          {lone !== null && <span className="ptab on">{lone}</span>}
          {hidden.length > 0 && (
            <Link className="ptab more" to={to("projects")} title="All projects">
              {hidden.length} more
            </Link>
          )}
          {/* The projects' own +, the strip's end (Paul, 11-16: "connected to the project list"). */}
          <button type="button" className="ptab add" aria-label="New project" title="New project"
            onClick={() => {
              askNew()
              if (id || location.pathname !== "/") navigate("/")
            }}>
            +
          </button>
        </nav>
      )}
      <span className="ptabs-said" ref={beside}>
        <ProjectWarnings project={id} warnings={saidOfFile} />
        {children}
      </span>
      <div className="ptabs-ghost" aria-hidden>
        <div ref={sizes}>
          {order.map((row) => (
            <span key={row.id} className={row.id === id ? "on" : undefined}>
              {row.name}
            </span>
          ))}
          <span>{order.length} more</span>
          <span>+</span>
          {lone !== null && <span className="on">{lone}</span>}
        </div>
      </div>
    </div>
  )
}

/** How the page looks (cl-1097): the open project's own, else everywhere's. What isn't read yet keeps what's shown; everywhere's, never
 *  set on this computer, is what this browser shows. */
function useAppearance(id: string | null, readable: boolean) {
  const { client, stream } = useConnection()
  const everywhere = useQuery(appearanceQuery(client))
  const { data: ownAppearance } = useQuery({
    ...projectQuery(client, stream, id ?? ""),
    enabled: Boolean(id) && readable,
    select: selectProjectAppearance,
  })
  const seeded = useRef(false)
  useEffect(() => {
    if (everywhere.data !== null || seeded.current) return
    seeded.current = true
    void client.setAppearance(lookShown.get()).catch(() => { seeded.current = false })
  }, [everywhere.data, client])
  const own = id && readable ? ownAppearance : null
  const wanted = own === undefined ? undefined : (own ?? everywhere.data ?? undefined)
  const key = wanted && JSON.stringify(wanted)
  useLayoutEffect(() => {
    if (wanted && key !== JSON.stringify(lookShown.get())) showAppearance(wanted)
  }, [key])
}

/** A new project, made in place over the empty canvas (cl-980): the strip's + asks for one, as a first drop does. A press that began outside it,
 *  or Esc, puts it away; a drop waiting on it hears so. Made, it opens, or the drop goes on into it. */
function NewProject() {
  const navigate = useNavigate()
  const queries = useQueryClient()
  const isPresent = useIsPresent()
  const held = useRef<HTMLElement>(null)
  const holding = useRef(false)
  const hold = useCallback((now: boolean) => { holding.current = now }, [])
  useEffect(() => {
    if (!isPresent) return
    const inside = (element: Element) => Boolean(held.current?.contains(element) || element.closest("header.top"))
    const click = (event: MouseEvent) => {
      if (!holding.current && event.button === 0 && event.target instanceof Element && !inside(event.target) && pressBeganOutside(inside)) giveUp()
    }
    const key = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented || holding.current) return
      event.preventDefault()
      giveUp()
    }
    window.addEventListener("click", click)
    window.addEventListener("keydown", key, true)
    return () => {
      window.removeEventListener("click", click)
      window.removeEventListener("keydown", key, true)
    }
  }, [isPresent])
  const created = (project: Come) => {
    const ask = asked.get()
    asked.set(null)
    rememberProject(queries, project)
    if (project.said?.length) here(project.said.join(" "), undefined, { project: project.id })
    if (ask?.by === "drop") ask.resolve(project)
    else navigate(projectPath(project))
  }
  return (
    <div className="home" style={{ pointerEvents: isPresent ? undefined : "none" }}>
      <m.section
        ref={held}
        className="new-project"
        aria-label="New project"
        initial={{ opacity: 0, y: 10, scale: 0.97 }}
        animate={{ opacity: 1, y: 0, scale: 1 }}
        exit={{ opacity: 0, y: 6, scale: 0.98 }}
        transition={POPOVER_TRANSITION}
        style={{ pointerEvents: isPresent ? undefined : "none" }}
      >
        <ProjectCreate autoFocus onCreated={created} onCancel={giveUp} onHolding={hold} />
      </m.section>
    </div>
  )
}

/** A drawer of the open project's own data, by where it is (its runs, a run, a new run, its assets): its title. */
function ownTitle(path: string): string | null {
  const [, drawer, number] = /\/(runs|new|assets)(?:\/([^/]+))?\/?$/.exec(path) ?? []
  if (drawer === "runs") return number ? `Run ${number}` : "Runs"
  return drawer === "new" ? "New run" : drawer === "assets" ? "Assets" : null
}

function MainMenuNav({ children }: { children: ReactNode }) {
  const isPresent = useIsPresent()
  return (
    <m.nav
      role="menu"
      data-exiting={isPresent ? undefined : ""}
      initial={{ opacity: 0, y: -6, scale: 0.96 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      exit={{ opacity: 0, y: -4, scale: 0.97 }}
      transition={POPOVER_TRANSITION}
      style={{ transformOrigin: "top right", pointerEvents: isPresent ? undefined : "none" }}
    >
      {children}
    </m.nav>
  )
}

/** All but the canvas, a click away. */
function MainMenu({ id, readable, canLock, locking, onLock }: { id: string | null; readable: boolean; canLock: boolean; locking: boolean; onLock: () => void }) {
  const { client } = useConnection()
  const to = useTo()
  const [open, setOpen] = useState(false)
  const held = useRef<HTMLDivElement>(null)
  const trigger = useRef<HTMLButtonElement>(null)
  const shut = useCallback(() => setOpen(false), [])
  useEffect(() => {
    if (!open) return
    const items = () => [...(held.current?.querySelectorAll<HTMLElement>("[role=menuitem]:not(:disabled)") ?? [])]
    const away = (event: Event) => {
      if (!held.current?.contains(event.target as globalThis.Node)) shut()
    }
    const key = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault()
        event.stopPropagation()
        shut()
        trigger.current?.focus({ preventScroll: true })
        return
      }
      if (event.key === "Tab") {
        shut()
        return
      }
      if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)) return
      const rows = items()
      if (!rows.length) return
      const active = document.activeElement as HTMLElement | null
      if (active && active !== document.body && !held.current?.contains(active)) return
      event.preventDefault()
      event.stopPropagation()
      const at = active ? rows.indexOf(active) : -1
      let next = 0
      if (event.key === "Home") next = 0
      else if (event.key === "End") next = rows.length - 1
      else if (event.key === "ArrowDown") next = at < 0 ? 0 : (at + 1) % rows.length
      else next = at < 0 ? rows.length - 1 : (at - 1 + rows.length) % rows.length
      rows[next].focus({ preventScroll: true })
    }
    window.addEventListener("pointerdown", away)
    window.addEventListener("keydown", key, true)
    return () => {
      window.removeEventListener("pointerdown", away)
      window.removeEventListener("keydown", key, true)
    }
  }, [open, shut])
  return (
    <div
      className="main-menu"
      ref={held}
      onKeyDown={(event) => {
        // These keys activate the menu's native controls, not the canvas's pan or take shortcuts.
        if (event.key === "Enter" || event.key === " ") event.stopPropagation()
      }}
    >
      <button ref={trigger} type="button" className="tb main-menu-trigger" aria-label="Menu" aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen((now) => !now)}>
        <Icon name="menu" />
      </button>
      <AnimatePresence>
        {open && (
          <MainMenuNav key="main-menu-nav">
            {id && <RunsLink to={to("runs")} counted={readable} role="menuitem" onClick={shut} />}
            <Link className="tb" role="menuitem" to={to("machines")} onClick={shut}>
              Machines
            </Link>
            <Link className="tb" role="menuitem" to={to("packages")} onClick={shut}>
              Installations
            </Link>
            {id && (
              <Link className="tb" role="menuitem" to={to("assets")} onClick={shut}>
                Assets
              </Link>
            )}
            {id && <Link className="tb" role="menuitem" to={to("project-settings")} onClick={shut}>Project settings</Link>}
            {/* Last, Account then Settings (Paul, 11-16). */}
            {!client.transport.channel && (
              <Link className="tb" role="menuitem" to={to("account")} onClick={shut}>
                Account
              </Link>
            )}
            <Link className="tb" role="menuitem" to={to("settings")} onClick={shut}>
              Settings
            </Link>
            {canLock && (
              <>
                <hr />
                <button type="button" role="menuitem" className="tb danger" disabled={locking} onClick={() => { shut(); onLock() }}>
                  {locking ? "Locking…" : "Lock project"}
                </button>
              </>
            )}
          </MainMenuNav>
        )}
      </AnimatePresence>
    </div>
  )
}

export function Shell() {
  const { client, stream, bridge, outbox, canvases, retireProject, privateViewEpoch } = useConnection()
  const privateEpoch = useSignal(privateViewEpoch)
  const id = useProjectId()
  useLayoutEffect(() => {
    noteProject.set(id ?? undefined)
    return () => noteProject.set(undefined)
  }, [id])
  const making = useSignal(asked)
  // A project opened: what the + asked for is put away.
  useEffect(() => { if (id && asked.get()?.by === "plus") asked.set(null) }, [id])
  const vault = useQuery({
    ...vaultQuery(client, id ?? ""),
    enabled: Boolean(id),
    // Plain projects whose vault status arrived in `/address` skip the extra serial `/vault` read (cl-1399 WL-5);
    // encrypted or remembered-private projects keep `staleTime: 0` for a fresh `/vault` check on every open.
    staleTime: (query) => {
      const held = query.state.data
      return held && !held.encrypted && held.state === "plain" && !privateProject(id) ? Number.POSITIVE_INFINITY : 0
    },
  })
  const live = useSignal(stream.health).state === "live"
  const tabVisible = useSignal(tabShown)
  const [verified, setVerified] = useState<string | null>(null)
  const [checking, setChecking] = useState(false)
  // A cached unlocked status is not authority after selecting or adopting a project.
  const freshChecked = vault.isSuccess && vault.isFetchedAfterMount
  // Asked anew, and with the stream there to say of a lock that comes after.
  const uncover = useCallback((answer: { isError: boolean }) => { if (!answer.isError && stream.health.get().state === "live") setChecking(false) }, [stream])
  // Cached ordinary content stays editable offline; a remembered private project needs fresh verification.
  const knownPlainCache = Boolean(id && vault.data?.encrypted === false && vault.data.state === "plain" && !privateProject(id))
  const checked = freshChecked || knownPlainCache
  const allowed = Boolean(vault.data && (vault.data.state === "plain" || vault.data.state === "unlocked"))
  const uncertain = Boolean(vault.data?.encrypted && vault.isError)
  const revoked = Boolean(checked && vault.data?.encrypted && (vault.data.state === "locked" || vault.data.state === "locking"))
  // An encrypted one only while its stream is live: a lock is said there.
  const heard = live || !vault.data?.encrypted
  const readable = !id || (verified === id && checked && allowed && !checking && !uncertain && heard)
  // Temporary verification covers the existing canvas. Its private drafts, queued edits and
  // imports stay in memory; only a confirmed lock releases their ownership.
  const heldCanvas = !id || (verified === id && !revoked)
  useLayoutEffect(() => {
    if (readable) return
    const pause = (event: Event) => { if (event.target instanceof HTMLMediaElement) event.target.pause() }
    for (const media of document.querySelectorAll<HTMLMediaElement>("video,audio")) media.pause()
    // Also stop a pending source load from starting playback after the cover appeared.
    document.addEventListener("play", pause, true)
    return () => document.removeEventListener("play", pause, true)
  }, [readable])
  // Opened here: used now, as Calcifer records it when it's shown.
  useEffect(() => { if (id && readable) opened(id) }, [id, readable])
  // Not as the stream comes back: what the vault said before that is old by then, and the next effect asks it anew.
  useEffect(() => {
    if (checked && document.visibilityState === "visible" && heard) setChecking(false)
  }, [id, vault.dataUpdatedAt, vault.isFetchedAfterMount, checked, vault.data?.encrypted])
  // An encrypted project's page is covered while its stream is down: a Calcifer that crashed said no `locking`, and the page shows nothing
  // of it until the stream is back and the vault still says unlocked (cl-1067).
  useEffect(() => {
    if (!id || !vault.data?.encrypted) return
    if (!live) { setChecking(true); return }
    void vault.refetch().then(uncover)
  }, [id, vault.data?.encrypted, live, vault.refetch])
  const to = useTo()
  const navigate = useNavigate()
  const location = useLocation()
  const matches = useMatches()
  const outlet = useOutlet()
  const [history, setHistory] = useState<HTMLElement | null>(null)
  const [assistant, setAssistant] = useState<HTMLElement | null>(null)
  // The first import on an empty canvas makes a project: the same canvas stays mounted, so nothing on it is lost.
  const adopted = useRef(new Map<string, string>())
  const hostKey = (id && adopted.current.get(id)) ?? id ?? "empty"
  // Switching projects, the canvas last shown stays, still and inert, until the next is checked: the frame stays, and the screen never goes
  // blank between them (cl-980, Paul 11-13). Not from or to an encrypted project, and never the next one's own canvas (a first drop's,
  // adopted): those are covered until they're checked, as before.
  // The next one's canvas view is read first, as its canvas would read it before drawing anything: until it's here, the last canvas stays.
  const nextView = useQuery({ ...projectViewQuery(client, stream, id ?? ""), enabled: Boolean(id) && readable })
  // And its state, which says how it looks (cl-1097): the last canvas stays until the next one shows in its own colors.
  const nextState = useQuery({
    ...projectQuery(client, stream, id ?? ""),
    enabled: Boolean(id) && readable,
    select: selectProjectLoaded,
  })
  const viewing = readable && Boolean(id) && (!nextView.data || !nextState.data) && !nextView.error && !nextState.error
  // Stop streaming events for plain projects while the tab is hidden once loaded (keeping the cl-1360 cursor so return
  // replays deltas in one frame); encrypted projects keep their own visibility-lock handling untouched (cl-1399 WL-7).
  const hidePlain = Boolean(id && !tabVisible && knownPlainCache && !viewing)
  const shownProject = readable && !hidePlain ? id : null
  useEffect(() => {
    stream.show(shownProject)
    return () => stream.show(null)
  }, [stream, shownProject])
  useAppearance(id, readable)
  const shown = useRef<{ id: string | null; key: string } | null>(null)
  if (readable && heldCanvas && !viewing) shown.current = { id, key: hostKey }
  const last = shown.current
  const plainNext = Boolean(id) && !privateProject(id) && !vault.data?.encrypted
  const waiting = (!readable && (checking || !checked) && !vault.isError) || viewing
  const between = plainNext && waiting && last && last.id !== id && last.key !== hostKey && !privateProject(last.id) ? last : null
  const queries = useQueryClient()
  const lockingSet = useSignal(lockingProjects)
  const locking = Boolean(id && lockingSet.has(id))
  useReloadHold(lockingSet.size > 0)
  const vaultState = vault.data?.state
  useEffect(() => { if (id && vaultState === "unlocked") sayEnded(id) }, [id, vaultState])
  const canLock = canLockVault(vault.data, { id, readable, remote: Boolean(client.transport.channel) })
  const lockProject = useCallback(async () => {
    if (!id || isProjectLocking(id)) return
    if (outbox.owed.get().count > 0) {
      here("Wait for your edits and uploads to finish saving, then lock it.")
      return
    }
    const targetId = id
    if (!beginProjectLock(targetId)) return
    const epoch = bridge.projectEpoch(targetId)
    try {
      const answer = await client.vaultChange(targetId, { action: "lock" })
      await applyVaultLock(queries, bridge, retireProject, targetId, epoch, answer)
    } catch (error) {
      here("Couldn't lock project", error)
      void queries.invalidateQueries({ queryKey: vaultKey(targetId) })
    } finally {
      endProjectLock(targetId)
    }
  }, [id, outbox, bridge, client, queries, retireProject])

  useLayoutEffect(() => {
    if (!id || !vault.data) { if (id) setVerified(null); return }
    if (vault.data.encrypted) protectProjectView(id, true)
    else if (freshChecked && vault.data.encrypted === false && vault.data.state === "plain") protectProjectView(id, false)
    if (checked && allowed && !checking && !uncertain) {
      bridge.allowProject(id)
      outbox.allowProject(id)
      setVerified(id)
      return
    }
    if (!revoked) return
    setVerified(null)
    retireProject(id)
    for (const media of document.querySelectorAll<HTMLMediaElement>("video,audio")) {
      media.pause(); media.removeAttribute("src"); media.load()
    }
    // The project's pictures, never the page's own (its logo).
    for (const image of document.querySelectorAll<HTMLImageElement>("img:not(.brand img)")) {
      if (image.src.startsWith("blob:")) URL.revokeObjectURL(image.src)
      image.removeAttribute("src")
    }

  }, [id, vault.data, freshChecked, checked, allowed, checking, uncertain, revoked, bridge, outbox, canvases, queries, retireProject])

  useEffect(() => {
    if (!id || !vault.data?.encrypted) return
    const cover = () => flushSync(() => setChecking(true))
    const recheck = () => {
      cover()
      void vault.refetch().then(uncover)
    }
    const visible = () => { if (document.visibilityState === "hidden") cover(); else recheck() }
    document.addEventListener("visibilitychange", visible)
    window.addEventListener("pagehide", cover)
    window.addEventListener("pageshow", recheck)
    return () => {
      document.removeEventListener("visibilitychange", visible)
      window.removeEventListener("pagehide", cover)
      window.removeEventListener("pageshow", recheck)
    }
  }, [id, vault.data?.encrypted, vault.refetch])

  useEffect(() => {
    if (!id || !vault.data?.encrypted || vault.data.state !== "unlocked" || vault.data.expires_at_ms == null) return
    const left = Math.max(0, vault.data.expires_at_ms - Date.now())
    // Activity anywhere (another tab, the CLI, a run) moves the deadline without a word to this tab: it's asked shortly before, and the
    // cover falls only on one that holds.
    const ask = left > 0 ? setTimeout(() => void vault.refetch(), Math.max(left / 2, left - EXPIRY_ASK_MS)) : undefined
    const timer = setTimeout(() => {
      flushSync(() => setChecking(true))
      void vault.refetch().then(uncover)
    }, left)
    return () => { clearTimeout(ask); clearTimeout(timer) }
  }, [id, vault.data?.encrypted, vault.data?.state, vault.data?.expires_at_ms, vault.refetch])

  useEffect(() => {
    if (!id || !readable || !vault.data?.encrypted) return
    let last = Number.NEGATIVE_INFINITY
    const interval = Math.min(10_000, Math.max(100, (vault.data?.idle_timeout_s || 30) * 1000 / 3))
    const activity = (event: Event) => {
      if (!event.isTrusted || document.visibilityState !== "visible" || performance.now() - last < interval) return
      if ((event.type === "play" || event.type === "timeupdate") && (!(event.target instanceof HTMLMediaElement) || event.target.paused || !event.target.controls)) return
      if (event.type === "pointermove" && (!(event instanceof PointerEvent) || event.buttons === 0)) return
      last = performance.now()
      void client.vaultChange(id, { action: "activity" }).catch(() => { void vault.refetch() })
    }
    for (const event of ["pointerdown", "pointermove", "keydown", "play", "timeupdate"]) document.addEventListener(event, activity, true)
    return () => { for (const event of ["pointerdown", "pointermove", "keydown", "play", "timeupdate"]) document.removeEventListener(event, activity, true) }
  }, [id, readable, vault.data?.encrypted, vault.data?.idle_timeout_s, client, vault.refetch])

  const adopt = useCallback(
    (project: string, code: string) => {
      // Keep the pending canvas in memory while its own fresh protection read
      // completes. Creation may be encrypted; never replace its validated status
      // with invented ordinary authority or allow persistence before that read.
      protectProjectView(project, true)
      adopted.current.set(project, "empty")
      rememberProject(queries, { id: project, code })
      setVerified(project)
      void queries.invalidateQueries({ queryKey: ["projects"] })
      navigate(projectPath({ code }, location.pathname.replace(/^\/$/, "")), { replace: true })
    },
    [navigate, location.pathname, queries],
  )

  useEffect(() => {
    // A file dropped outside the canvas must not make the browser open it.
    const stop = (event: DragEvent) => {
      if (event.dataTransfer?.types.includes("Files")) event.preventDefault()
    }
    window.addEventListener("dragover", stop)
    window.addEventListener("drop", stop)
    return () => {
      window.removeEventListener("dragover", stop)
      window.removeEventListener("drop", stop)
    }
  }, [])

  const mixedDrawer = /(?:^|\/)(?:runs|new|packages|models)(?:\/|$)/.test(location.pathname)
  const drawerEpoch = mixedDrawer ? privateEpoch : 0
  const handle = matches[matches.length - 1]?.handle as { drawer?: "normal" | "wide" } | undefined
  // Every drawer opens and closes whether or not the open project is locked (Paul, 11-16: "should not depend upon the main screen"). One of
  // the project's own data, while it isn't read, holds only its title, and says so once it's known to be locked; one it held stays covered
  // while it's checked again.
  const own = id && handle?.drawer ? ownTitle(location.pathname) : null
  const sealed = Boolean(own && !readable)
  const covered = sealed && heldCanvas
  // A click off the open drawer closes it, as Esc does (Paul, 11-12), but only a press and a release both off it: never a selection or a drag
  // from inside it (cl-923). What's clicked in the top bar, a menu or a dialog, or a link beside it, is that control's own.
  const drawer = useRef<HTMLElement>(null)
  const open = Boolean(handle?.drawer)
  useEffect(() => {
    if (!open) return
    const inside = (element: Element) => Boolean(drawer.current?.contains(element))
    const own = (element: Element) => inside(element) || Boolean(element.closest("header.top, .assistant, a[href], [role=menu], [role=dialog], dialog, .notes, .new-project"))
    const click = (event: MouseEvent) => {
      if (event.button === 0 && event.target instanceof Element && !own(event.target) && pressBeganOutside(own)) navigate(to())
    }
    const key = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented) return
      // Esc is first for what's over the canvas: a box in Focus, a menu.
      if (!(event.target instanceof Node && drawer.current?.contains(event.target)) && document.querySelector(".focus-viewport, [role=menu]:not([data-exiting]), .activity:not([data-exiting])")) return
      navigate(to())
    }
    window.addEventListener("click", click)
    window.addEventListener("keydown", key)
    return () => {
      window.removeEventListener("click", click)
      window.removeEventListener("keydown", key)
    }
  }, [open, navigate, to])
  const unsure = !readable && Boolean(id) && !between && (checking || !checked || uncertain || !heard)
  const meanwhile = useCoveredTyping(id, readable ? "shown" : unsure ? "covered" : revoked ? "locked" : "gone")
  const reserveHistory = !revoked && (!id || heldCanvas || Boolean(between) || waiting)
  const host = between
    ? { key: between.key, projectId: between.id, active: false, hidden: false, inert: true, history: null as HTMLElement | null, assistant: null as HTMLElement | null }
    : heldCanvas
      ? { key: hostKey, projectId: id, active: readable, hidden: !readable, inert: !readable || making?.by === "drop", history: readable ? history : null, assistant: readable ? assistant : null }
      : null
  return (
    <ProjectReadableProvider value={readable}>
    <div className="shell" data-drawer={handle?.drawer ?? "none"}>
      <header className="top">
        {/* In a project the cat and the assistant's symbol are one button (Paul, 12-30): AssistantCard lays it over both. */}
        <span className="brand" data-assistant={(id && !revoked) || undefined} ref={setAssistant}>
          <img src={logo} alt="" />
          {id && !revoked && <Icon name="assistant" />}
        </span>
        <span className="history-controls">
          <span className="history-slot" ref={setHistory} />
          {reserveHistory && (
            <span className="history-placeholder" aria-hidden="true" inert>
              <button type="button" className="tb" disabled tabIndex={-1}><Icon name="undo" /></button>
              <button type="button" className="tb" disabled tabIndex={-1}><Icon name="redo" /></button>
              <button type="button" className="tb" disabled tabIndex={-1}><Icon name="trash" /></button>
              <button type="button" className="tb" disabled tabIndex={-1}><Icon name="upload" /></button>
            </span>
          )}
        </span>
        <ProjectTabs id={id} folder={vault.data?.path} readable={readable}>
          <Connectivity />
        </ProjectTabs>
        <MachineTabs to={to} projectId={id} readable={readable} locked={revoked} />
        {readable && <Notes />}
        <MainMenu id={id} readable={readable} canLock={canLock} locking={locking} onLock={() => void lockProject()} />
      </header>
      {host && (
        // A first drop waiting on its project holds the canvas still: its box keeps its name field for when the project is made.
        <div hidden={host.hidden} inert={host.inert} style={{ display: host.hidden ? "none" : "contents" }}>
          <CanvasHost key={host.key} projectId={host.projectId} active={host.active} history={host.history} assistant={host.assistant} onAdopt={adopt} />
        </div>
      )}
      <AnimatePresence>{making && !id && <NewProject key="new-project" />}</AnimatePresence>
      {!readable && id && !between && (unsure ? <main className="gate">{meanwhile}{vault.isError && <><p>Couldn't check whether this project is locked.</p><button className="tb" type="button" onClick={() => void vault.refetch()}>Try again</button></>}</main> : location.pathname.endsWith("/project-settings") ? <main className="gate">{meanwhile}<p>{vault.data?.state === "locked" ? "This project is locked." : vault.data?.state === "locking" && vault.data.holding !== "left" ? "Locking this project…" : "This project isn't locked yet."}</p></main> : <ProjectLocked id={id}>{meanwhile}</ProjectLocked>)}
      <AnimatePresence>
        {handle?.drawer && (
          <m.aside
            key="drawer"
            ref={drawer}
            className="drawer"
            data-kind={handle.drawer}
            hidden={covered}
            inert={covered}
            style={covered ? { display: "none" } : undefined}
            initial={{ opacity: 0, x: 24 }}
            animate={{ opacity: 1, x: 0 }}
            exit={{ opacity: 0, x: 28 }}
            transition={DRAWER_TRANSITION}
          >
            {sealed && !heldCanvas
              ? <DrawerFrame title={own ?? ""}>{revoked && !checking && <p>Unlock this project to see this.</p>}</DrawerFrame>
              : <Fragment key={drawerEpoch}>{outlet}</Fragment>}
          </m.aside>
        )}
      </AnimatePresence>
      {!handle?.drawer && readable && outlet}
      {readable && <Here project={id} />}
    </div>
    </ProjectReadableProvider>
  )
}

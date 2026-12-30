import { useQuery } from "@tanstack/react-query"
import { AnimatePresence, m, useIsPresent } from "framer-motion"
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react"
import { flushSync } from "react-dom"
import { Link, useLocation } from "react-router-dom"
import { moving } from "../../api/moving"
import { machinesQuery, projectQuery } from "../../api/queries"
import { useConnection } from "../../app/Connection"
import type { Machine, Operation } from "../../api/calcifer"
import type { Project } from "../../types"
import { Icon } from "../../ui/Icon"
import { POPOVER_TRANSITION } from "../../ui/motion"
import { say } from "../../ui/notes"
import { useSignal } from "../../ui/signal"
import { Bar, useNow } from "../common"
import { ordinal } from "../format"
import { downloadWait, runName as runLabel, settled, waitWords, workWords } from "../runs/words"
import { Checks, Spec } from "./RenderHere"
import { activeActivity, anchorOf, byRelation, type CancelTarget, clientFraction, clientFrom, clientFunction, clientWords, type Doing, doingGpus, doingOf, fetchesWords, fractionOf, gpuLabel, type GpuSegment, isTargetCanceling, KINDS, namedOf, onlyBrings, operationCancelTargets, operationName, operationWords, runCancelTarget, runName, segmentByGpu, showRow, speculativeFraction, speculativeOf, type SpeculativePreload, speculativeSummary, speculativeWords, waitingWords, waits, working, withFiles } from "./activity"
import type { MachinesAsk } from "./Machines"
import { useRemovalsTold } from "./removals"
import { Stop } from "./Stop"
import { CameBack } from "./End"
import { called, cameBackNew, endsWords, gpusWords, isMachineBusy, slowWords, stableName, stateWords } from "./words"
import "./MachineTabs.css"

type Mark = "broken" | "slow" | "up" | "download" | "upload" | "install" | "work" | "idle" | "preload"

/** Red blinks broken and yellow coming up. Up, each thing it does: an arrow glowing while weights or a result arrive or files go, a package while one installs, green
 *  blinking while it runs inference; steady grey with nothing to do (plus a muted download arrow while speculatively preloading). Steady red
 *  first while something makes its runs slow (cl-913). */
function marksOf(machine: Machine, doing: Doing[], speculative: SpeculativePreload[]): Mark[] {
  if (cameBackNew(machine)) return ["up"]
  if (machine.broken || machine.end_failed || machine.disk_full || machine.unreachable_since_ms || machine.rental?.unreachable_since_ms) return ["broken"]
  if (machine.state === "booting" || machine.state === "ending") return ["up"]
  if (machine.state !== "ready" && machine.state !== "stopped") return ["broken"]
  const kinds = new Set(
    doing.map((one) =>
      one.kind === "run"
        ? working(one.run, one.on)
          ? "work"
          : "waits"
        : one.kind === "other"
          ? one.state === "running"
            ? "work"
            : "waits"
          : one.kind === "client"
            ? one.other.running
              ? "work"
              : one.other.bytes_left
                ? "download"
                : "waits"
            : one.kind === "operation"
              ? KINDS[one.operation.kind].mark
              : one.kind,
    ),
  )
  const marks: Mark[] = (["download", "upload", "install", "work"] as const).filter((kind) => kinds.has(kind))
  const idleMarks: Mark[] = speculative.length ? ["idle", "preload"] : ["idle"]
  return [...(slowWords(machine).length ? (["slow"] as const) : []), ...(marks.length ? marks : idleMarks)]
}

function MarkOf({ mark }: { mark: Mark }) {
  if (mark === "download" || mark === "upload" || mark === "install" || mark === "preload")
    return (
      <span className={`mark ${mark}`}>
        <Icon name={mark === "install" ? "package" : mark === "upload" ? "upload" : "download"} />
      </span>
    )
  return <span className={`dot ${mark}`} />
}

/** A tab's marks, name and how many function runs, its GPUs' work, every computer's: an install or a download is listed, not counted
 *  (cl-889). */
function Face({ machine, doing, speculative }: { machine: Machine; doing: Doing[]; speculative: SpeculativePreload[] }) {
  const total = doing.filter((one) => (one.kind === "run" && one.run.kind === "call") || one.kind === "client").length
  return (
    <>
      {marksOf(machine, doing, speculative).map((mark) => (
        <MarkOf key={mark} mark={mark} />
      ))}
      <b>{called(machine)}</b>
      {total > 0 && <span className="load">{total}</span>}
    </>
  )
}

const sentence = (text: string) => text.charAt(0).toUpperCase() + text.slice(1)

function GpuTag({ gpus }: { gpus?: readonly number[] | null }) {
  const label = gpuLabel(gpus)
  if (!label) return null
  return (
    <span className="gpu-tag" data-gpus={label}>
      {label}
    </span>
  )
}

function Row({
  doing,
  allDoing,
  boxes,
  to,
  activity,
  now,
  rowGpus,
  cancelingKeys,
  onCancel,
}: {
  doing: Doing
  allDoing: Doing[]
  boxes: Map<number, string>
  to: (rest?: string) => string
  activity: Operation[]
  now: number
  rowGpus: number[]
  cancelingKeys: ReadonlySet<string>
  onCancel: (targets: CancelTarget[]) => void
}) {
  if (doing.kind === "boot")
    return (
      <li className="doing">
        <MarkOf mark="up" />
        <b>{doing.name}</b>
        {doing.words && <span className="said">{doing.words}</span>}
      </li>
    )
  if (doing.kind === "hold")
    return (
      <li className="doing" data-doing="hold">
        <MarkOf mark="idle" />
        <b>{doing.words}</b>
      </li>
    )
  if (doing.kind === "client") {
    const { other } = doing
    const fraction = clientFraction(other)
    return (
      <li className="doing" data-doing="client">
        <MarkOf mark={other.running ? "work" : other.bytes_left ? "download" : "idle"} />
        <b title={other.function}>{clientFunction(other)}</b>
        <span className="row-end">
          <GpuTag gpus={rowGpus} />
          <span className="kind">{clientFrom(other)}</span>
        </span>
        {fraction !== undefined && <Bar fraction={fraction} />}
        <span className="said">{clientWords(other, now)}</span>
      </li>
    )
  }
  if (doing.kind === "other")
    return (
      <li className="doing" data-doing="other">
        <MarkOf mark={doing.state === "running" ? "work" : "idle"} />
        <b>{doing.locked ? "A locked project's run" : doing.own ? "This project's run" : "Another project's run"}</b>
        <span className="row-end">
          <GpuTag gpus={rowGpus} />
          <span className="kind">{sentence(doing.state)}</span>
        </span>
      </li>
    )
  if (doing.kind !== "run") {
    const { operation } = doing
    const { mark, word } = KINDS[operation.kind]
    const said = operationWords(operation)
    const fraction = operation.kind === "install" ? undefined : fractionOf(operation)
    const targets = operationCancelTargets(operation, allDoing)
    const uncanceled = targets.filter((cancelTarget) => !isTargetCanceling(cancelTarget, allDoing, cancelingKeys))
    const opCanceling = targets.length > 0 && uncanceled.length === 0 && !operation.unnamed
    return (
      <li className="doing" data-doing={operation.kind} data-operation={operation.id}>
        <MarkOf mark={opCanceling ? "idle" : mark} />
        <b title={fetchesWords(operation)}>{operationName(operation, boxes)}</b>
        <span className="row-end">
          <span className="kind">{word}</span>
          {uncanceled.length > 0 && (
            <button
              type="button"
              className="row-cancel"
              aria-label={`Cancel ${word.toLowerCase()}`}
              title={uncanceled.length === 1 ? `Cancel ${uncanceled[0].label}` : `Cancel ${uncanceled.length} runs`}
              onClick={(event) => {
                event.preventDefault()
                event.stopPropagation()
                onCancel(uncanceled)
              }}
            >
              ×
            </button>
          )}
          <Stop operation={operation} />
        </span>
        {!opCanceling && fraction !== undefined && <Bar fraction={fraction} />}
        {(opCanceling || said) && <span className="said">{opCanceling ? "Canceling…" : said}</span>}
      </li>
    )
  }
  const { run, on } = doing
  const fraction = run.progress?.done_fraction
  const going = working(run, on)
  // Waiting on an install or downloads, it says so and leads there, which alone shows how far it is (cl-1205, cl-1218).
  const waited = namedOf(activity, run, on)
  const cancelTarget = runCancelTarget(run)
  const canceling = Boolean(!settled(run) && (run.cancel_requested || (cancelTarget && cancelingKeys.has(cancelTarget.key))))
  const said = run.status === "canceled"
    ? "Canceled"
    : canceling
      ? "Canceling…"
      : waited.length
        ? waitingWords(waited)
        : waits(run) && !downloadWait(run)
          ? waitWords(run.waiting) || (run.queue_position ? `Queued, ${ordinal(run.queue_position)} in line` : "Queued")
          : workWords(run, now)
  return (
    <li className="doing" data-doing="run" data-run={run.number}>
      <MarkOf mark={going && !canceling ? "work" : "idle"} />
      <Link
        to={run.project_id ? to(`runs/${run.number}`) : run.machine ? to(`machines/${encodeURIComponent(run.machine)}`) : to("machines")}
        title={run.project_id ? `Run ${runLabel(run)}: ${run.target}` : run.target}
      >
        <b>{runName(run, boxes)}</b>
      </Link>
      <span className="row-end">
        <GpuTag gpus={!waited.length ? rowGpus : undefined} />
        <span className="kind">{run.project_id ? `Run ${runLabel(run)}` : "Job"}</span>
        {cancelTarget && !canceling && (
          <button
            type="button"
            className="row-cancel"
            aria-label="Cancel run"
            title="Cancel"
            onClick={(event) => {
              event.preventDefault()
              event.stopPropagation()
              onCancel([cancelTarget])
            }}
          >
            ×
          </button>
        )}
      </span>
      {going && !canceling && fraction != null && <Bar fraction={fraction} />}
      {!canceling && run.status !== "canceled" && waited.length ? (
        <a className="said waits" href={`#${anchorOf(waited[0].id)}`} title={waited.map(fetchesWords).join("; ")} onClick={(event) => { event.preventDefault(); showRow(event.currentTarget, waited[0].id) }}>
          {said}
        </a>
      ) : (
        said && <span className="said">{said}</span>
      )}
    </li>
  )
}

function SpeculativeRow({ item }: { item: SpeculativePreload }) {
  const fraction = speculativeFraction(item)
  return (
    <li className="doing speculative" data-doing="speculative" data-preload={item.key}>
      <MarkOf mark="preload" />
      <b title={item.subject || item.label}>{item.label}</b>
      <span className="row-end">
        <GpuTag gpus={item.stage === "loading" ? item.gpus : undefined} />
        <span className="kind">Preload</span>
      </span>
      {fraction !== undefined && <Bar fraction={fraction} />}
      <span className="said">{speculativeWords(item)}</span>
    </li>
  )
}

/** What a machine is working on, under its chip, as Chrome's downloads under its button (Paul 11-16): each thing a line with how far it
 *  is, then its Render here and Details. On a project that isn't read, no Render here: a locked one says how to get it (cl-1099). Open
 *  until a press elsewhere or Escape. */
function Activity({
  machine,
  doing,
  speculative,
  boxes,
  to,
  chip,
  projectId,
  readable,
  locked,
  cancelingKeys,
  onCancel,
  close,
}: {
  machine: Machine
  doing: Doing[]
  speculative: SpeculativePreload[]
  boxes: Map<number, string>
  to: (rest?: string) => string
  chip: HTMLElement
  projectId: string | null
  readable: boolean
  locked: boolean
  cancelingKeys: ReadonlySet<string>
  onCancel: (targets: CancelTarget[]) => void
  close: () => void
}) {
  const held = useRef<HTMLDivElement>(null)
  const isPresent = useIsPresent()
  const showIdleCountdown =
    machine.state === "ready" &&
    machine.kind === "rental" &&
    !isMachineBusy(machine) &&
    machine.status?.idle_deadline_ms != null
  const now = useNow(doing.some((one) => one.kind === "run" || one.kind === "client" || one.kind === "hold") || showIdleCountdown)
  const [at, setAt] = useState<{ top: number; right: number } | null>(null)
  useLayoutEffect(() => {
    const place = () => {
      const box = chip.getBoundingClientRect()
      setAt({ top: box.bottom + 6, right: Math.max(8, innerWidth - box.right) })
    }
    place()
    window.addEventListener("resize", place)
    return () => window.removeEventListener("resize", place)
  }, [chip])
  useEffect(() => {
    if (!isPresent) return
    const away = (event: PointerEvent) => {
      const target = event.target as globalThis.Node
      if (!held.current?.contains(target) && !chip.contains(target)) close()
    }
    const key = (event: KeyboardEvent) => {
      if (event.key === "Escape") close()
    }
    window.addEventListener("pointerdown", away)
    window.addEventListener("keydown", key)
    return () => {
      window.removeEventListener("pointerdown", away)
      window.removeEventListener("keydown", key)
    }
  }, [chip, close, isPresent])
  const activity = activeActivity(machine, readable ? projectId : null)
  const segments = segmentByGpu(machine, doing.filter((item) => item.kind !== "run" || !onlyBrings(item.run, item.on)), (item) => doingGpus(item, machine))
  const hasGpuSegments = segments.some((segment) => segment.kind === "gpu")
  const showSegmentHead = (segment: GpuSegment<Doing>) =>
    segment.kind === "gpu" || hasGpuSegments || segment.items.some((item) => item.kind !== "boot" && item.kind !== "hold")
  const details = (
    <Link className="more" to={to(`machines/${encodeURIComponent(stableName(machine))}`)} onClick={close}>
      Details
    </Link>
  )
  return (
    <m.div
      className="activity"
      data-exiting={isPresent ? undefined : ""}
      ref={held}
      role="dialog"
      aria-label={`What ${called(machine)} is doing`}
      initial={{ opacity: 0, y: -6, scale: 0.97 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      exit={{ opacity: 0, y: -4, scale: 0.97 }}
      transition={POPOVER_TRANSITION}
      style={{
        ...(at ? { top: at.top, right: at.right } : { visibility: "hidden" }),
        transformOrigin: "top right",
        pointerEvents: isPresent ? undefined : "none",
      }}
    >
      <header>
        <Spec machine={machine} now={now} />
        {showIdleCountdown && <small className="activity-idle">{endsWords(machine, now)}</small>}
      </header>
      <CameBack machine={machine} />
      {slowWords(machine).map((line) => (
        <p className="warn slow" key={line}>
          {line}
        </p>
      ))}
      {segments.length ? (
        <div className="gpu-segments">
          {segments.map((segment) => (
            <section
              key={segment.key}
              className="gpu-segment"
              data-segment={segment.key}
              data-segment-kind={segment.kind}
            >
              {showSegmentHead(segment) && (
                <div className="gpu-segment-head">
                  <span className="gpu-segment-label">{segment.label}</span>
                  {segment.detail && <span className="gpu-segment-detail">{segment.detail}</span>}
                </div>
              )}
              {segment.idle ? (
                <p className="gpu-segment-idle">
                  <span className="dot idle" />
                  Idle
                </p>
              ) : (
                <ul>
                  {segment.items.map((one) => (
                    <Row
                      key={one.key}
                      doing={one}
                      allDoing={doing}
                      boxes={boxes}
                      to={to}
                      activity={activity}
                      now={now}
                      rowGpus={doingGpus(one, machine)}
                      cancelingKeys={cancelingKeys}
                      onCancel={onCancel}
                    />
                  ))}
                </ul>
              )}
            </section>
          ))}
        </div>
      ) : (
        <p className="said">Nothing running.</p>
      )}
      {speculative.length > 0 && (
        <ul className="speculative-list" aria-label="Preloads">
          {speculative.map((item) => (
            <SpeculativeRow key={item.key} item={item} />
          ))}
        </ul>
      )}
      <footer>
        {readable ? <Checks machine={machine}>{details}</Checks> : <div className="checks">{locked && <span className="said">Unlock this project to render here.</span>}{details}</div>}
      </footer>
    </m.div>
  )
}

const selectMachineTabsProject = (state: Project) => ({
  machines: state.machines ?? [],
  making: state.assets.flatMap((asset) => (asset.making ?? []).map((number) => [number, asset.name] as const)),
})

/** Each machine, top right, `local` first: what it's doing at a glance, and a click shows each thing with how far it is, and Render here,
 *  which makes it one of the open project's preferred machines, green (Paul 11-12). Kept by the stream. As many as fit the strip's width,
 *  the rest behind "N more", which lists them first, and the strip ends in + for a new machine wherever renting is (Paul 11-16). As
 *  ProjectTabs fits its own: a hidden copy of every tab says what each takes, what it holds refits it in that frame, a size by the next. A
 *  project that isn't `readable` (`locked`, or being checked) is asked nothing, and what of it is on a machine is its state alone (cl-1099). */
export function MachineTabs({ to, projectId, readable, locked }: { to: (rest?: string) => string; projectId: string | null; readable: boolean; locked: boolean }) {
  const { client, stream } = useConnection()
  const location = useLocation()
  const { data: list, isPending } = useQuery(machinesQuery(client))
  const files = useSignal(moving)
  const data = useMemo(() => list && { ...list, machines: list.machines.map((machine) => withFiles(machine, files)) }, [list, files])
  const { data: read } = useQuery({
    ...projectQuery(client, stream, projectId ?? ""),
    enabled: Boolean(projectId) && readable,
    select: selectMachineTabsProject,
  })
  const project = readable ? read : undefined
  const doing = (machine: Machine) => doingOf(machine, projectId, !readable)
  const speculative = (machine: Machine) => speculativeOf(machine, projectId, !readable)
  const [open, setOpen] = useState<{ name: string; chip: HTMLElement } | null>(null)
  useEffect(() => {
    if (/(?:^|\/)machines(?:\/|$)/.test(location.pathname)) setOpen(null)
  }, [location.pathname])
  const [cancelingKeys, setCancelingKeys] = useState<ReadonlySet<string>>(() => new Set())
  const inFlightCancels = useRef<Set<string>>(new Set())
  const [count, setCount] = useState(Number.POSITIVE_INFINITY)
  const strip = useRef<HTMLElement>(null)
  const sizes = useRef<HTMLDivElement>(null)
  const renting = !client.transport.channel
  const chosen = project?.machines ?? []
  // Every machine, every rental of the account whoever rented it, one still booting too (cl-1193): `local`, then those working for this
  // project, then the rest.
  const machines = (data?.machines ?? [])
    .filter((machine) => machine.kind !== "rental" || machine.state !== "ended")
    .sort(byRelation(projectId, chosen))
  const tabs = machines.slice(0, Math.max(count, 1))
  const hidden = machines.slice(tabs.length)
  const named = machines.map((machine) => machine.name).join(" ")
  const fit = useRef(() => count)

  useLayoutEffect(() => {
    fit.current = () => {
      const [held, ghost] = [strip.current, sizes.current]
      if (!held || !ghost) return count
      const style = getComputedStyle(held)
      const space = (Number.parseFloat(style.maxWidth) || Number.POSITIVE_INFINITY) - Number.parseFloat(style.paddingLeft) - Number.parseFloat(style.paddingRight)
      const gap = Number.parseFloat(style.columnGap) || 0
      const widths = [...ghost.children].map((child) => child.getBoundingClientRect().width)
      const add = renting ? (widths.pop() ?? 0) : null
      const more = widths.pop() ?? 0
      const fits = (n: number) =>
        [...widths.slice(0, n), ...(n < widths.length ? [more] : []), ...(add === null ? [] : [add])].reduce((sum, each) => sum + each + gap, -gap) <= space
      if (fits(widths.length)) return widths.length
      let n = 1
      while (n < widths.length - 1 && fits(n + 1)) n++
      return n
    }
  })
  useLayoutEffect(() => {
    if (!isPending) setCount(fit.current())
  }, [named, renting, isPending])
  // Never inside the observer: WebKit says the loop (cl-973). The window's width moves the strip's (40vw); a tab's own, the hidden copy's.
  useLayoutEffect(() => {
    let frame = 0
    const refit = () => {
      cancelAnimationFrame(frame)
      frame = requestAnimationFrame(() => flushSync(() => setCount(fit.current())))
    }
    const watch = new ResizeObserver(refit)
    if (sizes.current) watch.observe(sizes.current)
    window.addEventListener("resize", refit)
    return () => {
      cancelAnimationFrame(frame)
      watch.disconnect()
      window.removeEventListener("resize", refit)
    }
  }, [])

  useRemovalsTold(data?.machines)

  const boxes = new Map(project?.making ?? [])
  const shown = open && tabs.find((machine) => machine.name === open.name)

  // Drop optimistic cancel keys once SSE confirms (`cancel_requested` or settled/gone), never while a cancel request is still in flight.
  useEffect(() => {
    setCancelingKeys((prev) => {
      if (prev.size === 0) return prev
      const liveUncanceled = new Set<string>()
      for (const machine of machines) {
        const machineRuns = machine.status?.runs ?? []
        for (const held of machineRuns) {
          const run = held.run
          if (!run || settled(run) || run.cancel_requested) continue
          const target = runCancelTarget(run)
          if (target) liveUncanceled.add(target.key)
        }
        for (const operation of machine.status?.activity ?? []) {
          if (!operation.project) continue
          for (const number of operation.runs) {
            const known = machineRuns.find((held) => held.run?.project_id === operation.project && held.run?.number === number)?.run
            if (!known || (!settled(known) && !known.cancel_requested)) liveUncanceled.add(`${operation.project}:${number}`)
          }
        }
      }
      let changed = false
      const next = new Set<string>()
      for (const key of prev) {
        if (inFlightCancels.current.has(key) || liveUncanceled.has(key)) next.add(key)
        else changed = true
      }
      return changed ? next : prev
    })
  }, [machines])

  const cancelTargets = useCallback(
    (targets: CancelTarget[]) => {
      const todo = targets.filter((cancelTarget) => !inFlightCancels.current.has(cancelTarget.key))
      if (!todo.length) return
      for (const cancelTarget of todo) inFlightCancels.current.add(cancelTarget.key)
      setCancelingKeys((prev) => {
        const next = new Set(prev)
        for (const cancelTarget of todo) next.add(cancelTarget.key)
        return next
      })
      void Promise.allSettled(
        todo.map((cancelTarget) =>
          cancelTarget.project !== null
            ? client.cancelRun({ project: cancelTarget.project, run: cancelTarget.run })
            : client.cancelJob(cancelTarget.run),
        ),
      ).then((results) => {
        const failed: string[] = []
        results.forEach((result, index) => {
          const cancelTarget = todo[index]
          inFlightCancels.current.delete(cancelTarget.key)
          if (result.status === "rejected") {
            failed.push(cancelTarget.key)
            say(`Couldn't cancel ${cancelTarget.label}`, result.reason)
          }
        })
        if (failed.length) {
          setCancelingKeys((prev) => {
            const next = new Set(prev)
            for (const key of failed) next.delete(key)
            return next
          })
        }
      })
    },
    [client],
  )
  return (
    <>
      {!isPending && (machines.length > 0 || renting) && (
        <nav className="mtabs" aria-label="Machines" ref={strip}>
          {tabs.map((machine) => (
            <button
              key={machine.name}
              type="button"
              className={`mtab ${open?.name === machine.name ? "on" : ""} ${chosen.includes(machine.name) ? "render-here" : ""}`}
              data-machine={machine.name}
              data-slow={slowWords(machine).length ? "" : undefined}
              aria-expanded={open?.name === machine.name}
              title={[[gpusWords(machine), stateWords(machine, Date.now())].filter(Boolean).join(" · "), ...slowWords(machine), ...speculative(machine).map(speculativeSummary)].join("\n")}
              onClick={(event) => {
                const chip = event.currentTarget
                setOpen((now) => (now?.name === machine.name ? null : { name: machine.name, chip }))
              }}
            >
              <Face machine={machine} doing={doing(machine)} speculative={speculative(machine)} />
            </button>
          ))}
          {hidden.length > 0 && (
            <Link className="mtab more" to={to("machines")} state={{ first: hidden.map((machine) => machine.name) } satisfies MachinesAsk} title="All machines">
              {hidden.length} more
            </Link>
          )}
          {renting && (
            <Link className="ptab add" to={to("machines/new")} aria-label="Rent machine" title="Rent machine">
              + Rent
            </Link>
          )}
        </nav>
      )}
      <div className="mtabs-ghost" aria-hidden>
        <div ref={sizes}>
          {machines.map((machine) => (
            <span key={machine.name} className="mtab">
              <Face machine={machine} doing={doing(machine)} speculative={speculative(machine)} />
            </span>
          ))}
          <span className="mtab">{machines.length} more</span>
          {renting && <span className="ptab add">+ Rent</span>}
        </div>
      </div>
      <AnimatePresence>
        {open && shown && (
          <Activity
            key={shown.name}
            machine={shown}
            doing={doing(shown)}
            speculative={speculative(shown)}
            boxes={boxes}
            to={to}
            chip={open.chip}
            projectId={projectId}
            readable={readable}
            locked={locked}
            cancelingKeys={cancelingKeys}
            onCancel={cancelTargets}
            close={() => setOpen(null)}
          />
        )}
      </AnimatePresence>
    </>
  )
}

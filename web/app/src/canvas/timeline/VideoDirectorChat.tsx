import { type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react"
import type { Asks, DirectorLoopView } from "../../api/calcifer"
import { useConnection } from "../../app/Connection"
import { Icon } from "../../ui/Icon"
import { Markdown } from "../../ui/Markdown"
import { say } from "../../ui/notes"
import { useSignal } from "../../ui/signal"
import { useCanvasStore } from "../context"
import { MentionText, type ExtraMentionOption } from "../MentionText"
import { AsksNotice } from "../NoRoom"
import { counted, type Pasted, pastedIn } from "../pasted"
import { framePointToken } from "../ranges"
import { valueIn } from "../shown"
import type { NodeRecord } from "../state"
import { usePastedRanges } from "../usePastedRanges"
import { DirectorLoopBar } from "./DirectorLoopBar"
import {
  computeTimelineDiffChips,
  createDirectorClient,
  groupDirectorMessages,
  humanizeDirectorCall,
  isPreAcceptanceRefusal,
  threadAcceptedMessage,
  type DirectorSendReply,
  type DirectorThread,
  type DirectorTurnView,
  type TimelineDiffChip,
} from "./directorClient"
import {
  parseVideoPlan,
  rateOf,
  readyShotCount,
  shotColorIndex,
  shotDisplayLabel,
  type VideoPlanV2,
} from "./videoPlan"

const FIELD = "video_timeline"
const POLL_INTERVAL_MS = 1200

interface DisplayDirectorTurn extends DirectorTurnView {
  readonly status: "pending" | "done" | "failed"
  readonly error?: string
  readonly diffs?: readonly TimelineDiffChip[]
}

interface InFlightDirectorSend {
  readonly id: string
  readonly userText: string
  readonly startedAt: number
  readonly listeners: Set<() => void>
  done: boolean
  /** What it waits for the person's word on. */
  asks?: Asks
  stopRequested?: boolean
  reply?: DirectorSendReply | null
  recoveredThread?: DirectorThread | null
  derivedDiffs?: readonly TimelineDiffChip[]
  error?: string
}

/**
 * In-flight sends outlive tab switches and component unmounts so leaving the Chat tab never
 * aborts an active Director request. Keyed by `${projectId}\0${nodeId}`.
 */
const inFlightSends = new Map<string, InFlightDirectorSend>()
/** Computed diff chips keyed by `${projectId}\0${nodeId}\0${turnId}` so chips persist across tab switches. */
const turnDiffCache = new Map<string, readonly TimelineDiffChip[]>()

function sendKey(projectId: string, nodeId: string): string {
  return `${projectId}\0${nodeId}`
}

function diffKey(projectId: string, nodeId: string, turnId: string): string {
  return `${projectId}\0${nodeId}\0${turnId}`
}

function formatDuration(seconds: number): string {
  const safe = Math.max(0, seconds)
  const mins = Math.floor(safe / 60)
  const rem = safe % 60
  return `${mins}:${rem.toFixed(1).padStart(4, "0")}`
}

function fromWireTurn(
  turn: DirectorTurnView,
  diffs?: readonly TimelineDiffChip[],
): DisplayDirectorTurn {
  return {
    ...turn,
    status: "done",
    ...(diffs?.length ? { diffs } : {}),
  }
}

/**
 * Node-Scoped Qwen-4 Director `Chat` Tab (`cl-1847` §5 & `cl-1846`).
 * Bound to `GET/POST/DELETE /v1/projects/{id}/assets/{name}/director` and `POST .../director/stop`:
 * - Leaving the Chat tab never aborts an active request.
 * - On mount / tab return / reload, reconnects to Calcifer `running` state (`active_turn_id`) and polls until done.
 * - Sends idempotent mutations via `Client.write` with tracked `pasted` ranges.
 * - Renders one single Undo/Redo button at the end of each assistant reply using its shared `undo_tag`.
 */
export function VideoDirectorChat({
  name,
  view,
  status,
}: {
  readonly name: string
  readonly view: NodeRecord
  readonly status: ReactNode
}) {
  const store = useCanvasStore()
  const { client } = useConnection()
  const director = useMemo(() => createDirectorClient(client), [client])
  const entering = useSignal(store.focusEntering)
  const { history } = store
  useSignal(history.moved)
  useSignal(history.entries)

  const projectId = store.projectId
  const flightKey = projectId ? sendKey(projectId, view.id) : null

  const [turns, setTurns] = useState<DisplayDirectorTurn[]>([])
  const [remoteRunning, setRemoteRunning] = useState(false)
  /** What the message under way waits for the person's word on. */
  const [asks, setAsks] = useState<Asks>()
  const [activeTurnId, setActiveTurnId] = useState<string | null>(null)
  const [loopEnabled, setLoopEnabled] = useState(false)
  const [loopState, setLoopState] = useState<DirectorLoopView | null>(null)
  const [togglingLoop, setTogglingLoop] = useState(false)
  const [stopping, setStopping] = useState(false)
  const [clearing, setClearing] = useState(false)
  const [sendError, setSendError] = useState<string | null>(null)
  const [trackedFlight, setTrackedFlight] = useState<InFlightDirectorSend | null>(() =>
    flightKey ? inFlightSends.get(flightKey) ?? null : null,
  )

  const lastEtagRef = useRef<string | null>(null)
  const wasRunningRef = useRef(false)
  const listRef = useRef<HTMLDivElement>(null)
  const rootRef = useRef<HTMLDivElement>(null)

  const savedTimeline = valueIn(view, FIELD)
  const parsedPlan = useMemo(() => parseVideoPlan(savedTimeline), [savedTimeline])
  const plan: VideoPlanV2 | null = parsedPlan.invalid ? null : parsedPlan.plan
  const films = view.asset?.films ?? []

  const draft = view.ui.directorDraft ?? ""
  const getDraftText = () => store.getById(view.id)?.ui.directorDraft ?? ""
  const getDraftPasted = (): Pasted => store.getById(view.id)?.ui.directorDraftPasted ?? []
  const pastedTracker = usePastedRanges({
    getText: getDraftText,
    getPasted: getDraftPasted,
    onChange: (text, parts) => store.setDirectorDraft(name, text, parts),
  })

  const hydrateTurns = useCallback(
    (wireTurns: readonly DirectorTurnView[]) =>
      wireTurns.map((t) =>
        fromWireTurn(t, projectId ? turnDiffCache.get(diffKey(projectId, view.id, t.turn_id)) : undefined),
      ),
    [projectId, view.id],
  )

  const applyThreadSnapshot = useCallback(
    (thread: {
      readonly turns: readonly DirectorTurnView[]
      readonly running: boolean
      readonly active_turn_id?: string | null
      readonly asks?: Asks | null
      readonly timeline_etag: string
      readonly loop_enabled?: boolean
      readonly loop_state?: DirectorLoopView | null
    }) => {
      setAsks(thread.asks ?? undefined)
      setTurns(hydrateTurns(thread.turns))
      setRemoteRunning(Boolean(thread.running))
      setActiveTurnId(thread.active_turn_id ?? null)
      if (thread.loop_enabled !== undefined) {
        setLoopEnabled(Boolean(thread.loop_enabled))
      }
      setLoopState(thread.loop_enabled === false ? null : thread.loop_state ?? null)

      const prevEtag = lastEtagRef.current
      const etagChanged = Boolean(prevEtag && thread.timeline_etag && prevEtag !== thread.timeline_etag)
      if (thread.timeline_etag) lastEtagRef.current = thread.timeline_etag

      const currentRec = store.getById(view.id)
      const currentName = currentRec?.localName ?? name
      if (thread.running) {
        wasRunningRef.current = true
        store.setTabBadge(currentName, { chat: thread.asks ? "asks" : "working" })
      } else {
        if (wasRunningRef.current) {
          wasRunningRef.current = false
          setStopping(false)
          store.setTabBadge(currentName, { chat: undefined })
          if (etagChanged || thread.turns.some((t) => t.timeline_committed)) {
            store.ports.readAgain([store.servedName(currentName)], true)
            if (currentRec?.ui.focusTab === "chat") {
              store.setTabBadge(currentName, { video: "updated" })
            }
          }
        } else if (etagChanged) {
          store.ports.readAgain([store.servedName(currentName)], true)
        }
      }
    },
    [hydrateTurns, name, store, view.id],
  )

  // Load persisted node-scoped `DirectorThread` from `GET .../director` on mount / tab return / reload
  useEffect(() => {
    if (!projectId) return
    const abort = new AbortController()
    director
      .readThread(projectId, store.servedName(name), abort.signal)
      .then((thread) => {
        if (abort.signal.aborted || !thread) return
        applyThreadSnapshot(thread)
      })
      .catch(() => {
        // Ignore transient load error on mount
      })
    return () => abort.abort()
  }, [applyThreadSnapshot, director, name, projectId, store])

  // Keep tracked in-flight send aligned if the focused node/project changes
  useEffect(() => {
    setTrackedFlight(flightKey ? inFlightSends.get(flightKey) ?? null : null)
  }, [flightKey])

  // Subscribe to any active in-flight send for this node so switching tabs away & back reconnects seamlessly
  useEffect(() => {
    const active = trackedFlight
    if (!active) return
    const onUpdate = () => {
      setAsks(active.done ? undefined : active.asks)
      if (!active.done) return
      setTrackedFlight((cur) => (cur === active ? null : cur))
      setStopping(false)
      if (active.recoveredThread) {
        applyThreadSnapshot(active.recoveredThread)
        if (active.error) setSendError(active.error)
        return
      }
      if (active.error) {
        setSendError(active.error)
      } else if (active.reply) {
        const added = active.reply.turns_added.length > 0 ? active.reply.turns_added : [active.reply.turn]
        const mapped = added.map((t, idx) =>
          fromWireTurn(t, idx === added.length - 1 ? active.derivedDiffs : undefined),
        )
        setTurns((prev) => {
          const seen = new Set(mapped.map((m) => m.turn_id))
          return [...prev.filter((t) => !seen.has(t.turn_id)), ...mapped]
        })
        if (active.reply.loop_enabled !== undefined) {
          setLoopEnabled(Boolean(active.reply.loop_enabled))
        }
        setLoopState(active.reply.loop_enabled === false ? null : active.reply.loop_state ?? null)
        setRemoteRunning(false)
        setActiveTurnId(null)
      }
    }
    if (active.done) {
      onUpdate()
      return
    }
    setAsks(active.asks)
    active.listeners.add(onUpdate)
    return () => {
      active.listeners.delete(onUpdate)
    }
  }, [applyThreadSnapshot, trackedFlight])

  // Poll `GET .../director` while Calcifer reports `running === true` or the director loop is active
  const localInFlight = trackedFlight && !trackedFlight.done ? trackedFlight : undefined
  const isLocalSending = Boolean(localInFlight)
  const loopActive = Boolean(
    loopEnabled && loopState && (loopState.status === "running" || loopState.status === "pausing"),
  )
  const isBusy = isLocalSending || remoteRunning || loopActive

  useEffect(() => {
    if (!projectId || (!remoteRunning && !loopActive)) return
    const abort = new AbortController()
    const poll = () => {
      void director
        .readThread(projectId, store.servedName(name), abort.signal)
        .then((thread) => {
          if (abort.signal.aborted || !thread) return
          applyThreadSnapshot(thread)
        })
        .catch(() => {
          // Keep polling through transient hiccups until abort/unmount
        })
    }
    const timer = setInterval(poll, POLL_INTERVAL_MS)
    return () => {
      clearInterval(timer)
      abort.abort()
    }
  }, [applyThreadSnapshot, director, loopActive, name, projectId, remoteRunning, store])

  useEffect(() => {
    if (!entering) {
      rootRef.current?.querySelector<HTMLElement>(".director-composer [contenteditable]")?.focus({ preventScroll: true })
    }
  }, [entering, name])

  useEffect(() => {
    const el = listRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [turns, isBusy])

  const fps = plan ? rateOf(plan) : 24
  const shotCount = plan?.shots.length ?? 0
  const readyCount = readyShotCount(plan, films)
  const draftCount = Math.max(0, shotCount - readyCount)
  const totalSeconds = plan ? plan.frames / fps : 0

  const extraOptions = useMemo<ExtraMentionOption[]>(() => {
    if (!plan) return []
    return plan.shots.map((s) => ({
      value: framePointToken(s.id, { by: "last" }),
      label: `${shotDisplayLabel(s)} · last frame`,
      badge: "Shot",
      shotColor: shotColorIndex(plan, s.id),
    }))
  }, [plan])

  const jumpToShot = (shotId?: string) => {
    store.setFocusTab(name, "video", shotId)
  }

  const sendMessage = (textOverride?: string) => {
    const rawDraft = textOverride ?? getDraftText()
    const rawPasted: Pasted = textOverride !== undefined ? [] : getDraftPasted()
    const lead = rawDraft.length - rawDraft.trimStart().length
    const text = rawDraft.trim()
    if (!text || isBusy) return

    const wirePasted = counted(pastedIn(rawPasted, lead, lead + text.length), text)
    const beforePlan = plan
    const beforeTurnIds = new Set(turns.map((t) => t.turn_id))
    const nodeId = view.id
    const currentName = store.getById(nodeId)?.localName ?? name

    if (!projectId) {
      setSendError("Open a project before messaging the Director.")
      return
    }

    setSendError(null)
    store.setDirectorDraft(currentName, "", [])

    const key = sendKey(projectId, nodeId)
    const flight: InFlightDirectorSend = {
      id: `local-${Date.now()}`,
      userText: text,
      startedAt: Date.now(),
      listeners: new Set(),
      done: false,
    }
    const notify = () => {
      for (const listener of [...flight.listeners]) listener()
    }
    inFlightSends.set(key, flight)
    setTrackedFlight(flight)
    store.setTabBadge(currentName, { chat: "working" })

    const served = store.servedName(currentName)
    // It's answered by its own request. Until then it looks whether the person is asked something, on whichever tab they are.
    const looks = setInterval(() => {
      const now = store.getById(nodeId)?.localName ?? currentName
      void director
        .readThread(projectId, store.servedName(now))
        .then((thread) => {
          if (flight.done || flight.stopRequested || !thread) return
          if (Boolean(thread.asks) !== Boolean(flight.asks)) store.setTabBadge(now, { chat: thread.asks ? "asks" : "working" })
          flight.asks = thread.asks ?? undefined
          notify()
        })
        .catch(() => {
          // The next look tries again
        })
    }, POLL_INTERVAL_MS)
    void director
      .sendMessage(projectId, served, {
        message: text,
        pasted: wirePasted,
        on: [],
        hub: "",
      })
      .then((reply) => {
        const latestRec = store.getById(nodeId)
        const latestName = latestRec?.localName ?? currentName
        if (reply) {
          const afterSaved = valueIn(latestRec ?? view, FIELD)
          const afterParsed = parseVideoPlan(afterSaved)
          const derivedDiffs: TimelineDiffChip[] | undefined =
            !afterParsed.invalid && beforePlan
              ? computeTimelineDiffChips(beforePlan, afterParsed.plan)
              : undefined
          const added = reply.turns_added.length > 0 ? reply.turns_added : [reply.turn]
          const lastTurn = added[added.length - 1]
          if (lastTurn && derivedDiffs?.length) {
            turnDiffCache.set(diffKey(projectId, nodeId, lastTurn.turn_id), derivedDiffs)
          }
          if (reply.timeline_etag) lastEtagRef.current = reply.timeline_etag
          if (reply.timeline_committed) {
            store.ports.readAgain([store.servedName(latestName)], true)
          }
          const tab = latestRec?.ui.focusTab ?? "video"
          if (tab === "chat") {
            store.setTabBadge(latestName, {
              chat: undefined,
              ...(reply.timeline_committed || derivedDiffs?.length ? { video: "updated" } : {}),
            })
          } else {
            store.setTabBadge(latestName, { chat: "updated" })
          }
          flight.reply = reply
          flight.derivedDiffs = derivedDiffs
        } else {
          // Route unavailable — Calcifer never accepted the message, so restore composer text cleanly
          store.setTabBadge(latestName, { chat: undefined })
          if (!(latestRec?.ui.directorDraft ?? "").trim()) {
            store.setDirectorDraft(latestName, rawDraft, rawPasted)
          }
          flight.error = "Couldn't reach Director right now."
        }
        flight.done = true
        if (inFlightSends.get(key) === flight) inFlightSends.delete(key)
        notify()
      })
      .catch(async (error) => {
        const latestRec = store.getById(nodeId)
        const latestName = latestRec?.localName ?? currentName
        if (flight.stopRequested) {
          store.setTabBadge(latestName, { chat: undefined })
          flight.done = true
          if (inFlightSends.get(key) === flight) inFlightSends.delete(key)
          notify()
          return
        }

        // Only restore composer text if Calcifer never accepted the request (HTTP 4xx refusal,
        // or confirmed absent in `GET .../director`). Never restore after a mid-stream disconnect
        // once Calcifer already persisted the turn!
        let shouldRestore = false
        let acceptedThread: DirectorThread | null = null
        if (isPreAcceptanceRefusal(error)) {
          shouldRestore = true
        } else {
          try {
            const refreshed = await director.readThread(projectId, store.servedName(latestName))
            if (!refreshed) {
              shouldRestore = true
            } else if (threadAcceptedMessage(refreshed, beforeTurnIds, text)) {
              acceptedThread = refreshed
              shouldRestore = false
            } else {
              shouldRestore = true
            }
          } catch {
            // Cannot reach Calcifer to confirm whether the turn was stored; avoid duplicating an accepted message.
            shouldRestore = false
          }
        }

        const freshRec = store.getById(nodeId)
        const freshName = freshRec?.localName ?? latestName
        if (acceptedThread) {
          flight.recoveredThread = acceptedThread
          if (!acceptedThread.running) {
            store.setTabBadge(freshName, { chat: undefined })
          }
        } else {
          store.setTabBadge(freshName, { chat: undefined })
          if (shouldRestore && !(freshRec?.ui.directorDraft ?? "").trim()) {
            store.setDirectorDraft(freshName, rawDraft, rawPasted)
          }
          flight.error = error instanceof Error ? error.message : String(error)
        }

        flight.done = true
        if (inFlightSends.get(key) === flight) inFlightSends.delete(key)
        if (flight.listeners.size === 0) {
          if (!acceptedThread) say("Couldn't send Director message", error)
        } else {
          notify()
        }
      })
      .finally(() => clearInterval(looks))
  }

  const stopDirector = async () => {
    if (!projectId || stopping) return
    setStopping(true)
    const activeFlight = flightKey ? inFlightSends.get(flightKey) : undefined
    if (activeFlight) activeFlight.stopRequested = true
    try {
      const res = await director.stopRun(projectId, store.servedName(name))
      if (!res) {
        if (activeFlight) activeFlight.stopRequested = false
        say("Couldn't stop Director right now.")
        setStopping(false)
        return
      }
      // Refresh thread immediately to reflect stopped state
      const thread = await director.readThread(projectId, store.servedName(name))
      if (thread) applyThreadSnapshot(thread)
    } catch (error) {
      if (activeFlight) activeFlight.stopRequested = false
      setStopping(false)
      say("Couldn't stop Director run", error)
    }
  }

  const clearThread = async () => {
    if (!projectId || clearing || isBusy) return
    setClearing(true)
    try {
      const res = await director.clearThread(projectId, store.servedName(name))
      setTurns([])
      setLoopState(null)
      setSendError(null)
      if (res) say("Director thread cleared")
    } catch (error) {
      say("Couldn't clear Director thread", error)
    } finally {
      setClearing(false)
    }
  }

  const toggleAutoDirect = async () => {
    if (!projectId || togglingLoop) return
    setTogglingLoop(true)
    try {
      const next = await client.toggleDirectorLoop(projectId, store.servedName(name), {
        enabled: !loopEnabled,
      })
      setLoopEnabled(Boolean(next.loop_enabled))
      setLoopState(next.loop_enabled ? next.loop_state ?? null : null)
      if (!next.loop_enabled) {
        const refreshed = await director.readThread(projectId, store.servedName(name))
        if (refreshed) applyThreadSnapshot(refreshed)
      }
    } catch (error) {
      say("Couldn't update Auto-direct setting", error)
    } finally {
      setTogglingLoop(false)
    }
  }

  const refreshAfterLoopMutation = useCallback(async () => {
    if (!projectId) return
    const served = store.servedName(name)
    store.ports.readAgain([served], true)
    try {
      const thread = await director.readThread(projectId, served)
      if (thread) applyThreadSnapshot(thread)
    } catch {
      // Ignore transient refresh failure
    }
  }, [applyThreadSnapshot, director, name, projectId, store])

  const messageGroups = useMemo(() => groupDirectorMessages(turns), [turns])
  const showPendingFlight = Boolean(
    isLocalSending && localInFlight && !turns.some((t) => t.turn_id === localInFlight.id),
  )
  const showRemoteRunning = Boolean(remoteRunning && !showPendingFlight)

  return (
    <div
      ref={rootRef}
      id="panel-chat"
      role="tabpanel"
      aria-labelledby="tab-chat"
      className="director-chat canvas-control"
    >
      <div className="director-bar">
        <div className="director-summary-pill">
          <strong>Director</strong>
          <span>
            {shotCount} {shotCount === 1 ? "shot" : "shots"} · {formatDuration(totalSeconds)} · {readyCount} ready · {draftCount} unrendered
          </span>
        </div>
        <div className="director-bar-actions">
          <button
            type="button"
            role="switch"
            aria-checked={loopEnabled}
            data-testid="director-loop-toggle"
            className={`tb director-loop-switch${loopEnabled ? " on" : ""}`}
            disabled={!projectId || togglingLoop}
            title="Opt-in per video: lets the Director propose an autonomous render, watch, and revise loop after you approve its shots and how often it may render."
            onClick={() => void toggleAutoDirect()}
          >
            Auto-direct: {loopEnabled ? "On" : "Off"}
          </button>
          {turns.length > 0 && (
            <button
              type="button"
              className="tb"
              disabled={clearing || isBusy}
              onClick={() => void clearThread()}
            >
              Clear chat
            </button>
          )}
          <button type="button" className="tb primary" onClick={() => jumpToShot()}>
            View on Timeline →
          </button>
        </div>
      </div>

      {loopEnabled && loopState && projectId && (
        <div className="director-loop-slot">
          <DirectorLoopBar
            client={client}
            projectId={projectId}
            boxName={store.servedName(name)}
            loop={loopState}
            onChange={(next) => {
              setLoopState(next)
              if (next.status === "running" || next.status === "pausing") {
                setRemoteRunning(true)
              } else {
                void refreshAfterLoopMutation()
              }
            }}
            onStopped={() => {
              void refreshAfterLoopMutation()
            }}
            onChosenFilm={() => {
              void refreshAfterLoopMutation()
            }}
          />
        </div>
      )}

      <div ref={listRef} className="director-log" role="log" aria-label="Director conversation">
        {messageGroups.length === 0 && !showPendingFlight && !showRemoteRunning && (
          <div className="director-empty">
            <p>Describe your scene, beats, or edits for <strong>{view.localName}</strong>.</p>
            <p className="muted">
              Type <code>&lt;</code> to mention characters, pictures, videos, audio tracks, or shots. Timeline edits are instant and undoable.
            </p>
          </div>
        )}

        {messageGroups.map((group) => {
          const allDiffs = group.steps.flatMap((s) => s.diffs ?? [])
          const historyEntry = group.undoKey ? history.entryOf(group.undoKey) : undefined
          const hasFooterActions = Boolean(
            allDiffs.length > 0 || (historyEntry && group.undoKey) || group.timelineCommitted,
          )
          const groupStatus = group.steps.some((s) => s.status === "pending")
            ? "pending"
            : group.steps[group.steps.length - 1]?.status ?? "done"

          return (
            <article key={group.id} className="director-turn" data-status={groupStatus}>
              {group.userText && (
                <div className="director-asked">
                  <p>{group.userText}</p>
                </div>
              )}
              <div className="director-answer">
                {group.steps.map((step) => (
                  <div key={step.turn_id} className="director-step">
                    {step.calls && step.calls.length > 0 && (
                      <div className="director-diffs" aria-label="Director actions">
                        {step.calls.map((call) => (
                          <span
                            key={call.id}
                            className={`director-diff-chip ${call.failed ? "diff-removed" : "diff-updated"}`}
                          >
                            {humanizeDirectorCall(call)}
                          </span>
                        ))}
                      </div>
                    )}
                    {step.answer_text && <Markdown text={step.answer_text} />}
                    {step.ended && <p className="director-note">{step.ended}</p>}
                    {step.error && (
                      <p className="director-error" role="alert">
                        {step.error}
                      </p>
                    )}
                  </div>
                ))}

                {hasFooterActions && (
                  <div className="director-diffs" role="group" aria-label="Timeline changes">
                    {allDiffs.map((chip) => (
                      <button
                        key={chip.id}
                        type="button"
                        className={`director-diff-chip diff-${chip.kind}`}
                        onClick={() => jumpToShot(chip.shotId)}
                      >
                        {chip.label}
                      </button>
                    ))}
                    {group.timelineCommitted && allDiffs.length === 0 && (
                      <button
                        type="button"
                        className="director-diff-chip diff-updated"
                        onClick={() => jumpToShot()}
                      >
                        Timeline updated →
                      </button>
                    )}
                    {historyEntry && group.undoKey && (
                      <button
                        type="button"
                        className="tb director-undo-btn"
                        onClick={() =>
                          historyEntry.undone
                            ? store.redo({ edit: group.undoKey })
                            : store.undo({ edit: group.undoKey })
                        }
                      >
                        {historyEntry.undone ? "Redo" : "Undo"}
                      </button>
                    )}
                  </div>
                )}
              </div>
            </article>
          )
        })}

        {showPendingFlight && localInFlight && (
          <article key={localInFlight.id} className="director-turn" data-status="pending">
            {/* Read with the thread already, after another tab. */}
            {!turns.some((t) => t.turn_id === activeTurnId) && (
              <div className="director-asked">
                <p>{localInFlight.userText}</p>
              </div>
            )}
            <div className="director-answer">
              <p className="director-note director-running-note" role="status">
                <span className="tab-badge-dot working" aria-hidden />
                {stopping ? "Stopping…" : "Planning timeline…"}
              </p>
            </div>
          </article>
        )}

        {showRemoteRunning && (
          <article key={activeTurnId ?? "director-running"} className="director-turn" data-status="pending">
            <div className="director-answer">
              <p className="director-note director-running-note" role="status">
                <span className="tab-badge-dot working" aria-hidden />
                {stopping ? "Stopping…" : "Director is working…"}
              </p>
            </div>
          </article>
        )}

        {asks && isBusy && !stopping && <AsksNotice name={name} asks={asks} chat />}

        {sendError && (
          <p className="director-error" role="alert">
            {sendError}
          </p>
        )}
      </div>

      {status}

      <div className="director-composer">
        <div className="director-composer-box" {...pastedTracker.containerProps}>
          <MentionText
            asset={name}
            place="director-chat"
            value={draft}
            label="Director message"
            placeholder="Describe beats, pacing, camera angles, or revisions… Type < to mention assets"
            missing={view.asset?.missing ?? []}
            thumbs={false}
            enterSubmits
            extraOptions={extraOptions}
            pasted={getDraftPasted}
            onDraft={pastedTracker.onDraft}
            onSave={() => {}}
            onSubmit={() => sendMessage()}
          />
          {isBusy ? (
            <button
              type="button"
              className="run director-send"
              disabled={stopping}
              onClick={() => void stopDirector()}
            >
              <Icon name="stop" />
              {stopping ? "Stopping…" : "Stop"}
            </button>
          ) : (
            <button
              type="button"
              className="run director-send"
              disabled={!draft.trim()}
              onClick={() => sendMessage()}
            >
              <Icon name="play" />
              Send
            </button>
          )}
        </div>
      </div>
    </div>
  )
}

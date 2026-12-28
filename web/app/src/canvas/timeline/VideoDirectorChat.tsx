import { type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react"
import { useConnection } from "../../app/Connection"
import { Icon } from "../../ui/Icon"
import { Markdown } from "../../ui/Markdown"
import { say } from "../../ui/notes"
import { useSignal } from "../../ui/signal"
import { useCanvasStore } from "../context"
import { MentionText, type ExtraMentionOption } from "../MentionText"
import { counted, type Pasted, pastedIn } from "../pasted"
import { framePointToken } from "../ranges"
import { valueIn } from "../shown"
import type { NodeRecord } from "../state"
import { usePastedRanges } from "../usePastedRanges"
import {
  computeTimelineDiffChips,
  createDirectorClient,
  groupDirectorMessages,
  type DirectorSendReply,
  type DirectorTurnView,
  type TimelineDiffChip,
} from "./directorClient"
import {
  addShotAndClip,
  parseVideoPlan,
  rateOf,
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
  readonly fallbackLocal?: boolean
}

interface InFlightDirectorSend {
  readonly id: string
  readonly userText: string
  readonly startedAt: number
  readonly listeners: Set<() => void>
  done: boolean
  stopRequested?: boolean
  reply?: DirectorSendReply | null
  derivedDiffs?: readonly TimelineDiffChip[]
  fallbackLocal?: boolean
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
  const [backendReady, setBackendReady] = useState<boolean | null>(null)
  const [remoteRunning, setRemoteRunning] = useState(false)
  const [activeTurnId, setActiveTurnId] = useState<string | null>(null)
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
      readonly timeline_etag: string
    }) => {
      setBackendReady(true)
      setTurns(hydrateTurns(thread.turns))
      setRemoteRunning(Boolean(thread.running))
      setActiveTurnId(thread.active_turn_id ?? null)

      const prevEtag = lastEtagRef.current
      const etagChanged = Boolean(prevEtag && thread.timeline_etag && prevEtag !== thread.timeline_etag)
      if (thread.timeline_etag) lastEtagRef.current = thread.timeline_etag

      const currentRec = store.getById(view.id)
      const currentName = currentRec?.localName ?? name
      if (thread.running) {
        wasRunningRef.current = true
        store.setTabBadge(currentName, { chat: "working" })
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
        if (abort.signal.aborted) return
        if (!thread) {
          setBackendReady(false)
          return
        }
        applyThreadSnapshot(thread)
      })
      .catch(() => {
        if (!abort.signal.aborted) setBackendReady(false)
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
      if (!active.done) return
      setTrackedFlight((cur) => (cur === active ? null : cur))
      setStopping(false)
      if (active.error) {
        setSendError(active.error)
      } else if (active.reply) {
        setBackendReady(true)
        const added = active.reply.turns_added.length > 0 ? active.reply.turns_added : [active.reply.turn]
        const mapped = added.map((t, idx) =>
          fromWireTurn(t, idx === added.length - 1 ? active.derivedDiffs : undefined),
        )
        setTurns((prev) => {
          const seen = new Set(mapped.map((m) => m.turn_id))
          return [...prev.filter((t) => !seen.has(t.turn_id)), ...mapped]
        })
        setRemoteRunning(false)
        setActiveTurnId(null)
      } else if (active.fallbackLocal) {
        setBackendReady(false)
        setTurns((prev) => [
          ...prev,
          {
            turn_id: active.id,
            ord: prev.length + 1,
            at_ms: active.startedAt,
            user_text: active.userText,
            answer_text:
              "Node-scoped Qwen-4 Director endpoints (`cl-1846`) are not active on this Calcifer instance yet. You can add this beat directly onto the timeline below, or refine shots on the **Video** tab.",
            timeline_committed: false,
            status: "done",
            fallbackLocal: true,
          },
        ])
      }
    }
    if (active.done) {
      onUpdate()
      return
    }
    active.listeners.add(onUpdate)
    return () => {
      active.listeners.delete(onUpdate)
    }
  }, [trackedFlight])

  // Poll `GET .../director` while Calcifer reports `running === true` (survives tab switches and reloads)
  const localInFlight = trackedFlight && !trackedFlight.done ? trackedFlight : undefined
  const isLocalSending = Boolean(localInFlight)
  const isBusy = isLocalSending || remoteRunning

  useEffect(() => {
    if (!projectId || !remoteRunning) return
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
  }, [applyThreadSnapshot, director, name, projectId, remoteRunning, store])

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
  const readyCount = plan?.shots.filter((s) => Boolean(s.take)).length ?? 0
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
    const nodeId = view.id
    const currentName = store.getById(nodeId)?.localName ?? name

    setSendError(null)
    store.setDirectorDraft(currentName, "", [])

    if (!projectId) {
      setBackendReady(false)
      setTurns((prev) => [
        ...prev,
        {
          turn_id: `local-${Date.now()}`,
          ord: prev.length + 1,
          at_ms: Date.now(),
          user_text: text,
          answer_text:
            "Node-scoped Qwen-4 Director endpoints (`cl-1846`) are not active on this Calcifer instance yet. You can add this beat directly onto the timeline below, or refine shots on the **Video** tab.",
          timeline_committed: false,
          status: "done",
          fallbackLocal: true,
        },
      ])
      return
    }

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
    void director
      .sendMessage(projectId, served, {
        message: text,
        pasted: wirePasted,
        on: store.ports.machines(),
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
          store.setTabBadge(latestName, { chat: undefined })
          flight.fallbackLocal = true
        }
        flight.done = true
        if (inFlightSends.get(key) === flight) inFlightSends.delete(key)
        notify()
      })
      .catch((error) => {
        const latestRec = store.getById(nodeId)
        const latestName = latestRec?.localName ?? currentName
        store.setTabBadge(latestName, { chat: undefined })
        if (flight.stopRequested) {
          flight.done = true
          if (inFlightSends.get(key) === flight) inFlightSends.delete(key)
          notify()
          return
        }
        // Restore unsent message text & pasted ranges back into composer if user hasn't typed a new draft
        if (!(latestRec?.ui.directorDraft ?? "").trim()) {
          store.setDirectorDraft(latestName, rawDraft, rawPasted)
        }
        const msg = error instanceof Error ? error.message : String(error)
        flight.error = msg
        flight.done = true
        if (inFlightSends.get(key) === flight) inFlightSends.delete(key)
        if (flight.listeners.size === 0) {
          say("Couldn't send Director message", error)
        } else {
          notify()
        }
      })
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
        say("Director stop endpoint is not active on this Calcifer instance yet.")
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
      setSendError(null)
      if (res) say("Director thread cleared")
    } catch (error) {
      say("Couldn't clear Director thread", error)
    } finally {
      setClearing(false)
    }
  }

  const addDraftAsShotLocally = (promptText: string) => {
    if (!plan) return
    const result = addShotAndClip(plan, { prompt: promptText, frames: Math.round(fps * 5) })
    void store.setField(name, FIELD, result.plan)
    store.setFocusTab(name, "video", result.shotId)
  }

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
          <strong>Qwen-4 Director</strong>
          <span>
            {shotCount} {shotCount === 1 ? "shot" : "shots"} · {formatDuration(totalSeconds)} · {readyCount} ready · {draftCount} draft
          </span>
        </div>
        <div className="director-bar-actions">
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

      {backendReady === false && turns.length === 0 && (
        <div className="director-status-banner">
          <span>
            Node-scoped Director chat ready for <code>cl-1846</code> backend. Draft your brief here or create shots directly on the timeline.
          </span>
        </div>
      )}

      <div ref={listRef} className="director-log" role="log" aria-label="Director conversation">
        {messageGroups.length === 0 && !showPendingFlight && !showRemoteRunning && (
          <div className="director-empty">
            <p>Describe your scene, beats, or edits for <strong>{view.localName}</strong>.</p>
            <p className="muted">
              Type <code>&lt;</code> to mention characters, images, videos, audio tracks, or <code>&lt;segN:t&gt;</code> shots. Timeline edits cost $0 GPU and are 1-click undoable.
            </p>
          </div>
        )}

        {messageGroups.map((group) => {
          const allDiffs = group.steps.flatMap((s) => s.diffs ?? [])
          const historyEntry = group.undoKey ? history.entryOf(group.undoKey) : undefined
          const hasFooterActions = Boolean(
            allDiffs.length > 0 || (historyEntry && group.undoKey) || group.timelineCommitted,
          )
          const fallbackStep = group.steps.find((s) => s.fallbackLocal && s.user_text)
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
                      <div className="director-diffs" aria-label="Director tool calls">
                        {step.calls.map((call) => (
                          <span key={call.id} className="director-diff-chip diff-updated">
                            {call.name}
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

                {fallbackStep && (
                  <div className="director-fallback-actions">
                    <button
                      type="button"
                      className="tb"
                      onClick={() => addDraftAsShotLocally(fallbackStep.user_text)}
                    >
                      + Add as Shot on V1
                    </button>
                  </div>
                )}
              </div>
            </article>
          )
        })}

        {showPendingFlight && localInFlight && (
          <article key={localInFlight.id} className="director-turn" data-status="pending">
            <div className="director-asked">
              <p>{localInFlight.userText}</p>
            </div>
            <div className="director-answer">
              <p className="director-note director-running-note" role="status">
                <span className="tab-badge-dot working" aria-hidden />
                {stopping ? "Stopping Director run…" : "Planning timeline with Qwen-4…"}
              </p>
            </div>
          </article>
        )}

        {showRemoteRunning && (
          <article key={activeTurnId ?? "director-running"} className="director-turn" data-status="pending">
            <div className="director-answer">
              <p className="director-note director-running-note" role="status">
                <span className="tab-badge-dot working" aria-hidden />
                {stopping ? "Stopping Director run…" : "Qwen-4 Director is working…"}
              </p>
            </div>
          </article>
        )}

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

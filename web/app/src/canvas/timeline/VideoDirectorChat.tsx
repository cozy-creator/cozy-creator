import { type ReactNode, useEffect, useMemo, useRef, useState } from "react"
import { useConnection } from "../../app/Connection"
import { Icon } from "../../ui/Icon"
import { Markdown } from "../../ui/Markdown"
import { say } from "../../ui/notes"
import { useSignal } from "../../ui/signal"
import { useCanvasStore } from "../context"
import { MentionText, type ExtraMentionOption } from "../MentionText"
import { framePointToken } from "../ranges"
import { valueIn } from "../shown"
import type { NodeRecord } from "../state"
import {
  computeTimelineDiffChips,
  createDirectorClient,
  directorEditKey,
  type DirectorTurnView,
  type TimelineDiffChip,
} from "./directorClient"
import {
  addShotAndClip,
  ensurePlanV2,
  rateOf,
  shotColorIndex,
  shotDisplayLabel,
  type VideoPlanV2,
} from "./videoPlan"

const FIELD = "video_timeline"

interface DisplayDirectorTurn extends DirectorTurnView {
  readonly status: "pending" | "done" | "failed"
  readonly error?: string
  readonly diffs?: readonly TimelineDiffChip[]
  readonly fallbackLocal?: boolean
}

function formatDuration(seconds: number): string {
  const safe = Math.max(0, seconds)
  const mins = Math.floor(safe / 60)
  const rem = safe % 60
  return `${mins}:${rem.toFixed(1).padStart(4, "0")}`
}

function fromWireTurn(turn: DirectorTurnView, diffs?: readonly TimelineDiffChip[]): DisplayDirectorTurn {
  return {
    ...turn,
    status: "done",
    ...(diffs?.length ? { diffs } : {}),
  }
}

/**
 * Node-Scoped Qwen-4 Director `Chat` Tab (`cl-1847` §5 & `cl-1846`).
 * Bound strictly to `GET/POST/DELETE /v1/projects/{id}/assets/{name}/director`:
 * displays persisted `DirectorTurnView` history, clickable Timeline Diff Chips, inline Undo/Redo
 * bound to `director_chat:${turn_id}`, tool call badges, and seamless `directorDraft` handoff.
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

  const [turns, setTurns] = useState<DisplayDirectorTurn[]>([])
  const [backendReady, setBackendReady] = useState<boolean | null>(null)
  const [sending, setSending] = useState(false)
  const [clearing, setClearing] = useState(false)
  const sendAbortRef = useRef<AbortController | null>(null)
  const listRef = useRef<HTMLDivElement>(null)
  const rootRef = useRef<HTMLDivElement>(null)

  const savedTimeline = valueIn(view, FIELD)
  const parsedPlan = useMemo(() => ensurePlanV2(savedTimeline), [savedTimeline])
  const plan: VideoPlanV2 | null = parsedPlan.invalid ? null : parsedPlan.plan

  const draft = view.ui.directorDraft ?? ""
  const setDraft = (next: string) => store.setDirectorDraft(name, next)

  // Load persisted node-scoped `DirectorThread` from `GET .../director`
  useEffect(() => {
    const projectId = store.projectId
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
        setBackendReady(true)
        setTurns(thread.turns.map((t) => fromWireTurn(t)))
      })
      .catch(() => {
        if (!abort.signal.aborted) setBackendReady(false)
      })
    return () => abort.abort()
  }, [director, store, name, store.projectId])

  useEffect(() => () => sendAbortRef.current?.abort(), [])

  useEffect(() => {
    if (!entering) {
      rootRef.current?.querySelector<HTMLElement>(".director-composer [contenteditable]")?.focus({ preventScroll: true })
    }
  }, [entering, name])

  useEffect(() => {
    const el = listRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [turns])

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

  const sendMessage = async (textOverride?: string) => {
    const text = (textOverride ?? draft).trim()
    if (!text || sending) return
    const projectId = store.projectId
    setDraft("")

    const optimisticId = `local-${Date.now()}`
    const beforePlan = plan

    setTurns((prev) => [
      ...prev,
      {
        turn_id: optimisticId,
        ord: prev.length + 1,
        at_ms: Date.now(),
        user_text: text,
        answer_text: "",
        timeline_committed: false,
        status: "pending",
      },
    ])
    setSending(true)
    store.setTabBadge(name, { chat: "working" })
    const abort = new AbortController()
    sendAbortRef.current = abort

    try {
      const reply = projectId
        ? await director.sendMessage(
            projectId,
            store.servedName(name),
            {
              message: text,
              on: store.ports.machines(),
              hub: "",
            },
            abort.signal,
          )
        : null
      if (reply) {
        setBackendReady(true)
        const afterSaved = valueIn(store.getById(view.id) ?? view, FIELD)
        const afterParsed = ensurePlanV2(afterSaved)
        const derivedDiffs: TimelineDiffChip[] | undefined =
          !afterParsed.invalid && beforePlan
            ? computeTimelineDiffChips(beforePlan, afterParsed.plan)
            : undefined
        const added = reply.turns_added.length > 0 ? reply.turns_added : [reply.turn]
        const mapped: DisplayDirectorTurn[] = added.map((t, idx) =>
          fromWireTurn(t, idx === added.length - 1 ? derivedDiffs : undefined),
        )
        setTurns((prev) => {
          const withoutOptimistic = prev.filter((t) => t.turn_id !== optimisticId)
          return [...withoutOptimistic, ...mapped]
        })
        if ((reply.timeline_committed || derivedDiffs?.length) && store.get(name)?.ui.focusTab === "chat") {
          store.setTabBadge(name, { video: "updated" })
        }
      } else {
        setBackendReady(false)
        setTurns((prev) =>
          prev.map((t) =>
            t.turn_id === optimisticId
              ? {
                  ...t,
                  status: "done",
                  fallbackLocal: true,
                  answer_text:
                    "Node-scoped Qwen-4 Director endpoints (`cl-1846`) are not active on this Calcifer instance yet. You can add this beat directly onto the timeline below, or refine shots on the **Video** tab.",
                }
              : t,
          ),
        )
      }
    } catch (error) {
      if (abort.signal.aborted) {
        setTurns((prev) =>
          prev.map((t) =>
            t.turn_id === optimisticId ? { ...t, status: "done", ended: "Stopped" } : t,
          ),
        )
      } else {
        const msg = error instanceof Error ? error.message : String(error)
        setTurns((prev) =>
          prev.map((t) =>
            t.turn_id === optimisticId ? { ...t, status: "failed", error: msg } : t,
          ),
        )
      }
    } finally {
      if (sendAbortRef.current === abort) sendAbortRef.current = null
      setSending(false)
      store.setTabBadge(name, { chat: undefined })
    }
  }

  const stopDirector = () => {
    sendAbortRef.current?.abort()
  }

  const clearThread = async () => {
    if (!store.projectId || clearing || sending) return
    setClearing(true)
    try {
      const res = await director.clearThread(store.projectId, store.servedName(name))
      setTurns([])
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
              disabled={clearing || sending}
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
        {turns.length === 0 && (
          <div className="director-empty">
            <p>Describe your scene, beats, or edits for <strong>{view.localName}</strong>.</p>
            <p className="muted">
              Type <code>&lt;</code> to mention characters, images, videos, audio tracks, or <code>&lt;segN:t&gt;</code> shots. Timeline edits cost $0 GPU and are 1-click undoable.
            </p>
          </div>
        )}
        {turns.map((turn) => {
          const editKey = directorEditKey(turn)
          const historyEntry = editKey ? history.entryOf(editKey) : undefined
          const hasDiffsOrUndo = Boolean((turn.diffs && turn.diffs.length > 0) || (historyEntry && editKey) || turn.timeline_committed)
          return (
            <article key={turn.turn_id} className="director-turn" data-status={turn.status}>
              {turn.user_text && (
                <div className="director-asked">
                  <p>{turn.user_text}</p>
                </div>
              )}
              <div className="director-answer">
                {turn.status === "pending" && !turn.answer_text && (
                  <p className="director-note">Planning timeline with Qwen-4…</p>
                )}
                {turn.calls && turn.calls.length > 0 && (
                  <div className="director-diffs" aria-label="Director tool calls">
                    {turn.calls.map((call) => (
                      <span key={call.id} className="director-diff-chip diff-updated">
                        {call.name}
                      </span>
                    ))}
                  </div>
                )}
                {turn.answer_text && <Markdown text={turn.answer_text} />}
                {turn.ended && <p className="director-note">{turn.ended}</p>}
                {turn.error && (
                  <p className="director-error" role="alert">
                    {turn.error}
                  </p>
                )}
                {hasDiffsOrUndo && (
                  <div className="director-diffs" role="group" aria-label="Timeline changes">
                    {(turn.diffs ?? []).map((chip) => (
                      <button
                        key={chip.id}
                        type="button"
                        className={`director-diff-chip diff-${chip.kind}`}
                        onClick={() => jumpToShot(chip.shotId)}
                      >
                        {chip.label}
                      </button>
                    ))}
                    {turn.timeline_committed && (!turn.diffs || turn.diffs.length === 0) && (
                      <button
                        type="button"
                        className="director-diff-chip diff-updated"
                        onClick={() => jumpToShot()}
                      >
                        Timeline updated →
                      </button>
                    )}
                    {historyEntry && editKey && (
                      <button
                        type="button"
                        className="tb director-undo-btn"
                        onClick={() =>
                          historyEntry.undone
                            ? store.redo({ edit: editKey })
                            : store.undo({ edit: editKey })
                        }
                      >
                        {historyEntry.undone ? "Redo" : "Undo"}
                      </button>
                    )}
                  </div>
                )}
                {turn.fallbackLocal && turn.user_text && (
                  <div className="director-fallback-actions">
                    <button
                      type="button"
                      className="tb"
                      onClick={() => addDraftAsShotLocally(turn.user_text)}
                    >
                      + Add as Shot on V1
                    </button>
                  </div>
                )}
              </div>
            </article>
          )
        })}
      </div>

      {status}

      <div className="director-composer">
        <div className="director-composer-box">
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
            onDraft={setDraft}
            onSave={() => {}}
            onSubmit={() => void sendMessage()}
          />
          {sending ? (
            <button type="button" className="run director-send" onClick={stopDirector}>
              <Icon name="stop" />
              Stop
            </button>
          ) : (
            <button
              type="button"
              className="run director-send"
              disabled={!draft.trim()}
              onClick={() => void sendMessage()}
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

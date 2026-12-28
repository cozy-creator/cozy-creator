import { type ReactNode, useEffect, useMemo, useRef, useState } from "react"
import { useConnection } from "../../app/Connection"
import { Icon } from "../../ui/Icon"
import { Markdown } from "../../ui/Markdown"
import { say } from "../../ui/notes"
import { useSignal } from "../../ui/signal"
import { useCanvasStore } from "../context"
import { Asks } from "../ChatWork"
import { MentionText, type ExtraMentionOption } from "../MentionText"
import { framePointToken } from "../ranges"
import { valueIn } from "../shown"
import type { NodeRecord } from "../state"
import {
  computeTimelineDiffChips,
  createDirectorClient,
  type AutonomousLoopStatus,
  type DirectorTurnRecord,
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

function formatDuration(seconds: number): string {
  const safe = Math.max(0, seconds)
  const mins = Math.floor(safe / 60)
  const rem = safe % 60
  return `${mins}:${rem.toFixed(1).padStart(4, "0")}`
}

/**
 * Node-Scoped Qwen-4 Director `Chat` Tab (`cl-1847` §5 & `cl-1846`).
 * Bound strictly to `node:<box_id>`: shows timeline summary, Scene Continuity Ledger drawer,
 * autonomous loop status + Stop button, clickable Timeline Diff Chips, inline Undo/Redo,
 * clarifying question quick replies, and seamless `directorDraft` handoff from the Video tab.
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

  const [turns, setTurns] = useState<DirectorTurnRecord[]>([])
  const [autonomous, setAutonomous] = useState<AutonomousLoopStatus | null>(null)
  const [ledgerOpen, setLedgerOpen] = useState(false)
  const [ledgerText, setLedgerText] = useState("")
  const [ledgerDirty, setLedgerDirty] = useState(false)
  const [backendReady, setBackendReady] = useState<boolean | null>(null)
  const [sending, setSending] = useState(false)
  const [stopping, setStopping] = useState(false)
  const listRef = useRef<HTMLDivElement>(null)
  const rootRef = useRef<HTMLDivElement>(null)

  const savedTimeline = valueIn(view, FIELD)
  const parsedPlan = useMemo(() => ensurePlanV2(savedTimeline), [savedTimeline])
  const plan: VideoPlanV2 | null = parsedPlan.invalid ? null : parsedPlan.plan

  const draft = view.ui.directorDraft ?? ""
  const setDraft = (next: string) => store.setDirectorDraft(name, next)

  // Load persisted node-scoped `director_turns` (degrading gracefully if cl-1846 backend isn't running yet)
  useEffect(() => {
    const projectId = store.projectId
    if (!projectId) return
    const abort = new AbortController()
    director
      .listTurns(projectId, store.servedName(name), abort.signal)
      .then((res) => {
        if (abort.signal.aborted) return
        if (!res) {
          setBackendReady(false)
          return
        }
        setBackendReady(true)
        setTurns([...res.turns])
        setAutonomous(res.autonomous ?? null)
        if (res.ledger !== undefined) {
          setLedgerText(res.ledger)
          setLedgerDirty(false)
        }
      })
      .catch(() => {
        if (!abort.signal.aborted) setBackendReady(false)
      })
    return () => abort.abort()
  }, [director, store, name, store.projectId])

  useEffect(() => {
    if (!entering) {
      rootRef.current?.querySelector<HTMLElement>(".director-composer [contenteditable]")?.focus({ preventScroll: true })
    }
  }, [entering, name])

  useEffect(() => {
    const el = listRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [turns, autonomous])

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
        asked_text: text,
        status: "streaming",
      },
    ])
    setSending(true)
    store.setTabBadge(name, { chat: "working" })

    try {
      const reply = projectId
        ? await director.sendTurn(projectId, store.servedName(name), { text })
        : null
      if (reply) {
        setBackendReady(true)
        const afterSaved = valueIn(store.getById(view.id) ?? view, FIELD)
        const afterParsed = ensurePlanV2(afterSaved)
        const derivedDiffs: TimelineDiffChip[] | undefined =
          reply.diffs && reply.diffs.length > 0
            ? [...reply.diffs]
            : !afterParsed.invalid && beforePlan
              ? computeTimelineDiffChips(beforePlan, afterParsed.plan)
              : undefined
        setTurns((prev) =>
          prev.map((t) =>
            t.turn_id === optimisticId ? { ...reply, diffs: derivedDiffs } : t,
          ),
        )
        if (derivedDiffs?.length && store.get(name)?.ui.focusTab === "chat") {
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
                  answer_text:
                    "Node-scoped Qwen-4 Director endpoints (`cl-1846`) are not active on this Calcifer instance yet. You can add this beat directly onto the timeline below, or refine shots on the **Video** tab.",
                }
              : t,
          ),
        )
      }
    } catch (error) {
      const msg = error instanceof Error ? error.message : String(error)
      setTurns((prev) =>
        prev.map((t) =>
          t.turn_id === optimisticId ? { ...t, status: "failed", error: msg } : t,
        ),
      )
    } finally {
      setSending(false)
      store.setTabBadge(name, { chat: undefined })
    }
  }

  const addDraftAsShotLocally = (promptText: string) => {
    if (!plan) return
    const result = addShotAndClip(plan, { prompt: promptText, frames: Math.round(fps * 5) })
    void store.setField(name, FIELD, result.plan)
    store.setFocusTab(name, "video", result.shotId)
  }

  const stopDirector = async () => {
    if (!store.projectId || stopping) return
    setStopping(true)
    try {
      await director.stop(store.projectId, store.servedName(name))
      setAutonomous(null)
    } finally {
      setStopping(false)
    }
  }

  const saveLedger = async () => {
    if (!store.projectId) return
    const ok = await director.updateLedger(store.projectId, store.servedName(name), ledgerText)
    if (ok) {
      setLedgerDirty(false)
      say("Scene Continuity Ledger saved")
    } else {
      say("Scene Continuity Ledger will sync once the Director backend (cl-1846) is active.")
      setLedgerDirty(false)
    }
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
          <button
            type="button"
            className="tb"
            aria-expanded={ledgerOpen}
            onClick={() => setLedgerOpen((o) => !o)}
          >
            Scene Ledger
          </button>
          <button type="button" className="tb primary" onClick={() => jumpToShot()}>
            View on Timeline →
          </button>
        </div>
      </div>

      {autonomous?.active && (
        <div className="director-autonomous-banner" role="status">
          <span>
            <strong>Autonomous loop:</strong>{" "}
            {autonomous.summary ||
              `${autonomous.phase === "watching" ? "Watching" : autonomous.phase === "revising" ? "Revising" : "Rendering"} ${autonomous.shot_id ?? "shot"}${autonomous.attempt ? ` · Attempt ${autonomous.attempt}/${autonomous.max_attempts ?? 3}` : ""}`}
          </span>
          <button type="button" className="tb" disabled={stopping} onClick={() => void stopDirector()}>
            <Icon name="stop" />
            Stop loop
          </button>
        </div>
      )}

      {ledgerOpen && (
        <div className="director-ledger">
          <div className="director-ledger-head">
            <span>Scene Continuity Ledger (spatial blocking, props, wardrobe, lighting)</span>
            <button type="button" className="tb" disabled={!ledgerDirty} onClick={() => void saveLedger()}>
              Save ledger
            </button>
          </div>
          <textarea
            className="director-ledger-input"
            rows={4}
            placeholder="Qwen-4 records observed scene continuity here as shots render; edit freely to lock blocking, props, or wardrobe."
            value={ledgerText}
            onChange={(e) => {
              setLedgerText(e.target.value)
              setLedgerDirty(true)
            }}
          />
        </div>
      )}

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
          const editKey = turn.edit_id ? `director_chat:${turn.turn_id}` : undefined
          const historyEntry = editKey ? history.entryOf(editKey) : undefined
          return (
            <article key={turn.turn_id} className="director-turn" data-status={turn.status}>
              <div className="director-asked">
                <p>{turn.asked_text}</p>
              </div>
              <div className="director-answer">
                {turn.status === "streaming" && !turn.answer_text && (
                  <p className="director-note">Planning timeline with Qwen-4…</p>
                )}
                {turn.answer_text && <Markdown text={turn.answer_text} />}
                {turn.error && (
                  <p className="director-error" role="alert">
                    {turn.error}
                  </p>
                )}
                {turn.diffs && turn.diffs.length > 0 && (
                  <div className="director-diffs" role="group" aria-label="Timeline changes">
                    {turn.diffs.map((chip) => (
                      <button
                        key={chip.id}
                        type="button"
                        className={`director-diff-chip diff-${chip.kind}`}
                        onClick={() => jumpToShot(chip.shotId)}
                      >
                        {chip.label}
                      </button>
                    ))}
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
                {turn.asks && (
                  <Asks
                    name={name}
                    answer={turn.turn_id}
                    asks={turn.asks}
                    saying={false}
                    changed={false}
                  />
                )}
                {turn.choices && turn.choices.length > 0 && (
                  <div className="director-choices">
                    {turn.choices.map((choice) => (
                      <button
                        key={choice.label}
                        type="button"
                        className="tb director-choice-pill"
                        onClick={() => void sendMessage(choice.reply)}
                      >
                        {choice.label}
                      </button>
                    ))}
                  </div>
                )}
                {backendReady === false && turn.status === "done" && (
                  <div className="director-fallback-actions">
                    <button
                      type="button"
                      className="tb"
                      onClick={() => addDraftAsShotLocally(turn.asked_text)}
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
            <button type="button" className="run director-send" disabled={stopping} onClick={() => void stopDirector()}>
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

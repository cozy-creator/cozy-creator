import { AnimatePresence, m } from "framer-motion"
import { type HTMLAttributes, useEffect, useLayoutEffect, useRef, useState } from "react"
import { useConnection } from "../app/Connection"
import { useCanvasStore, useDraftTakes, useElement } from "./context"
import { FocusedCard } from "./Card"
import { UpscaleSign } from "./card/UpscaleSign"
import { CompareButton } from "./CompareTakes"
import { versionIn } from "./versions"
import { Icon } from "../ui/Icon"
import { ACCORDION_TRANSITION } from "../ui/motion"
import { LET_GO, type LetGo } from "./carry"
import type { CarriedFile } from "./CanvasStore"
import { actionsOn } from "./finished"
import { downloadable } from "./Media"
import { lookupTool } from "./autoRoute"
import { isEdit, fieldsOf, optionWord } from "./controls"
import { isRenderAsked } from "./state"
import { caretToEnd } from "./MentionText"
import { characterOf } from "./character/model"
import { NameField } from "./NameField"
import { canDraftNewTake } from "./takeOrder"
import { wantsModel } from "./cardViewModel"
import { isDraftMode, makingRun, orbitOf, shownOf, takeScope, takingOf, valueIn, viewedFailedVersion, watched } from "./shown"
import { RunDone, RunFace, useArriving } from "./RunFace"
import { WhyItFailed } from "./FailedTakePanel"
import { StateDot, viewState } from "./StateDot"
import { isFramed } from "./cardViewModel"
import { noHash } from "./text"
import { hasTimeline, isNewVideo, isVideoTimelineNode, makesShots, onTimeline } from "./timeline/opens"
import { OntoTimeline } from "./timeline/OntoTimeline"
import { parseVideoPlan } from "./timeline/videoPlan"
import { useSignal } from "../ui/signal"
import "./FocusedViewport.css"
import "./FocusLayout.css"

/** What's on a focused item rather than its background: full screen, all of it (cl-1080). */
const OWN = ".character-main, .focus-viewer[data-full], .media, .failed-take-panel, .tl, .tl-player, .tl-transport, .plan-status-area, .focus-heading, .focus-warnings, .run-face, .focus-references, .here-side, .here-under, .focus-below, .chat, .image-controls, .take-details, .focus-image-zoom, .focus-actions, .focus-crop-bar, .crop-overlay, .crop-toolbar, .shot-inspector, .dep-arc-lane, .director-chat, .timeline-quick-prompt, .pin-frame-popover, .video-focus-tabs, .video-minimal-controls, button, input, textarea, select, [contenteditable]"
const own = (element: Element) => Boolean(element.closest(OWN))

type Dropping = Pick<HTMLAttributes<HTMLElement>, "onDragEnter" | "onDragOver" | "onDragLeave" | "onDrop">

/** A workspace for one item. The Wander camera stays behind it, unchanged. Files dropped on it are for the item (`dropping`; `veil`, while they're held over it). */
export function FocusedViewport({ name, dropping, veil, onClose, onCopyVersion }: { name: string; dropping: Dropping; veil: boolean; onClose(): void; onCopyVersion(file: CarriedFile, x: number, y: number): void }) {
  const { client, status } = useConnection()
  const store = useCanvasStore()
  const view = useElement(name)
  const tools = useSignal(store.tools)
  const element = useRef<HTMLElement>(null)
  const nameButton = useRef<HTMLButtonElement>(null)
  const [actionsSlot, setActionsSlot] = useState<HTMLDivElement | null>(null)
  const entering = useSignal(store.focusEntering)
  // Drawn once it has something to show: a box on its way in has nothing yet.
  const shown = Boolean(view?.asset || view?.entity)
  useLayoutEffect(() => {
    if (!entering || !shown) return
    const frame = requestAnimationFrame(() => {
      const viewer = element.current?.querySelector<HTMLElement>(".character-scroll, .focus-viewer")
      const room = viewer?.clientWidth && viewer.clientHeight ? viewer : element.current?.querySelector<HTMLElement>(".focus-body")
      const rect = room?.getBoundingClientRect()
      store.ports.enterFocus(rect ? { x: rect.left, y: rect.top, width: rect.width, height: rect.height } : null)
    })
    return () => cancelAnimationFrame(frame)
  }, [entering, shown, name, store])
  // While it's open the canvas stops below its title row (app.css): no box or name of it beside Back to canvas, Render or ×.
  useLayoutEffect(() => {
    const heading = element.current?.querySelector<HTMLElement>(".focus-heading")
    if (!heading) return
    const root = document.documentElement
    const place = () => root.style.setProperty("--canvas-top", `${Math.ceil(heading.getBoundingClientRect().bottom)}px`)
    place()
    const watch = new ResizeObserver(place)
    watch.observe(heading)
    return () => {
      watch.disconnect()
      root.style.removeProperty("--canvas-top")
    }
  }, [shown])
  // Hidden while it enters, nothing in it can take the caret: once shown, its words do, typing going on from what they say (a prompt is
  // MentionText's `plaintext-only`). For brand-new empty video nodes (0 shots, 0 rendered takes, Video tab), focus the timeline quick-prompt bar (cl-1847 §1.1).
  const hereWords = Boolean(view?.ui.hereWords)
  const focusTab = view?.ui.focusTab ?? "video"
  const isEmptyNewVideo = Boolean(
    view &&
      isVideoTimelineNode(view) &&
      focusTab === "video" &&
      !view.asset?.prefixes?.some((v) => !v.failure) &&
      !view.asset?.sha256 &&
      (() => {
        const p = parseVideoPlan(valueIn(view, "video_timeline"))
        return !p.invalid && p.plan.shots.length === 0
      })(),
  )
  const draftState = useDraftTakes(name)
  const activeDraftMade = draftState.drafts.find((draft) => draft.id === draftState.activeDraftId)?.createdAt
  useEffect(() => {
    if (entering || !shown || (!hereWords && !isEmptyNewVideo) || store.get(name)?.ui.draftName !== undefined) return
    let frame = 0
    const place = () => {
      const current = store.get(name)
      if (store.focusEntering.get() || current?.ui.draftName !== undefined) return true
      const active = document.activeElement
      if (active instanceof HTMLElement && element.current?.contains(active) && (active.isContentEditable || ["INPUT", "TEXTAREA"].includes(active.tagName))) return true
      const selector = isEmptyNewVideo
        ? ".timeline-quick-prompt [contenteditable]:not([contenteditable='false'])"
        : ".focus-body [contenteditable]:not([contenteditable='false']), .focus-body textarea"
      if (!isEmptyNewVideo && !current?.ui.hereWords) return true
      const words = element.current?.querySelector<HTMLElement>(selector)
      if (!words) return false
      words.focus({ preventScroll: true })
      if (words.isContentEditable) caretToEnd(words)
      return document.activeElement === words
    }
    if (!place()) frame = requestAnimationFrame(() => { place() })
    return () => cancelAnimationFrame(frame)
  }, [entering, shown, hereWords, isEmptyNewVideo, activeDraftMade, name, store])
  useEffect(() => {
    const held = element.current
    if (!held) return
    const drop = (event: Event) => {
      const { load, x, y } = (event as LetGo).detail
      const onAsset = (event.target as Element).closest(".media, .here-under, .focus-below, .framed .focus-references, .image-controls, .character-main, .character-focus > .focus-references")
      const target = store.get(name)?.asset
      const acceptsDrop = Boolean(target?.kind === "image" && (target.tool || target.fields?.character))
      if (onAsset && acceptsDrop && load.name) { event.stopPropagation(); store.takeInto(name, [load.name]) }
      else if (onAsset && acceptsDrop && load.take && (!target?.fields?.character || Boolean(load.take.from && load.take.number))) { event.stopPropagation(); store.takePicture(name, load.take) }
      // Let go on what's Focus's own, as on the column it came from, it's put back: a drag begun in Focus and ended in it never leaves it
      // (Paul, 11-12). Over its background, Wander behind, it's copied there.
      else if (load.take && own(event.target as Element)) event.stopPropagation()
      else if (load.take) { event.stopPropagation(); onCopyVersion(load.take, x, y) }
    }
    held.addEventListener(LET_GO, drop)
    return () => held.removeEventListener(LET_GO, drop)
  }, [name, store, onCopyVersion])
  // Made, its file still on its way here: it says so as a render on its way does.
  const arriving = useArriving(view)
  // The run its render's row last spoke of: once its take lands the row stays, saying so (Paul, 11-12); one that made none goes (cl-1070).
  const going = view?.asset && (view.asset.standing === "making" || Boolean(view.ui.queued) || isRenderAsked(view)) ? makingRun(view) : arriving
  // On the timeline no words of the box itself are written. As Undo or another model takes the timeline away, the box's own page is back as it opens.
  const timeline = onTimeline(view)
  const edits = isEdit(view?.asset)
  const framed = (isFramed(view?.asset) || edits) && !store.chatOf(name)
  const planned = hasTimeline(view)
  const before = useRef({ name, timeline })
  useLayoutEffect(() => {
    const was = before.current
    before.current = { name, timeline }
    if (!view?.ui.here) return
    if (planned && view.ui.newTimeline) store.patchUi(name, { newTimeline: undefined })
    if (was.name !== name || was.timeline === timeline) return
    if (timeline) return store.patchUi(name, { hereWords: undefined, focusTab: view.ui.focusTab ?? "video" })
    if (view.ui.newTimeline === undefined && isNewVideo(view)) return store.patchUi(name, { newTimeline: true })
    const words = !view.asset?.sha256 && !view.asset?.prefixes?.some((take) => !take.failure)
    if (words) store.ensureDraftForLive(name)
    store.patchUi(name, { focusTab: undefined, newTimeline: undefined, hereWords: words || undefined })
  }, [name, timeline, planned, view, store])
  // One that makes something and has nothing to show has its words up, however it came to that: a model picked, an Undo, its last take deleted.
  const nothingYet = Boolean(
    view?.ui.here && canDraftNewTake(view.asset) && !timeline && !store.chatOf(name) && !view.asset?.fields?.character &&
      !view.asset?.sha256 && !view.asset?.prefixes?.some((take) => !take.failure) && !viewedFailedVersion(view) && going === undefined && view.asset?.standing !== "making" && !view.ui.queued && !isRenderAsked(view) && !watched(view),
  )
  const lacksWords = nothingYet && !(hereWords && draftState.drafts.length)
  useEffect(() => {
    if (lacksWords && !entering) store.openDraft(name)
  }, [lacksWords, entering, name, store])
  // Its model undone, there's nothing to write for: a file shows again, and an empty box asks for a model.
  const wordsForNothing = Boolean(hereWords && view?.asset && !view.asset.tool && view.asset.kind !== "text" && !timeline)
  useEffect(() => {
    if (wordsForNothing) store.patchUi(name, { hereWords: undefined })
  }, [wordsForNothing, name, store])
  const [spoke, setSpoke] = useState<{ name: string; run: number } | null>(null)
  useEffect(() => {
    if (going !== undefined) setSpoke({ name, run: going })
  }, [going, name])
  if (!view?.asset && !view?.entity) return null
  const backTo = view.ui.backTo && store.getById(view.ui.backTo)?.localName
  const viewedFile = shownOf(view)
  const failedTake = viewedFailedVersion(view)
  const video = isVideoTimelineNode(view) && !orbitOf(viewedFile)
  const videoToolFields = video && view.asset ? fieldsOf(view.asset, tools) : []
  // Owner decision (2026-12-28): strictly ONLY Quality and Turbo appear on generative video nodes.
  const qualityField = videoToolFields.find((f) => f.field === "quality")
  const turboField = videoToolFields.find((f) => f.field === "turbo")
  const qualityValue = qualityField ? (valueIn(view, "quality") ?? qualityField.default ?? "") : ""
  const turboValue = turboField ? Boolean(valueIn(view, "turbo") ?? turboField.default) : false
  const videoBadge = focusTab === "chat" ? (view.ui.tabBadge?.video ?? (view.asset?.standing === "making" || view.ui.queued ? "working" : undefined)) : undefined
  const chatBadge = focusTab === "video" ? (view.ui.tabBadge?.chat ?? (view.asset?.director === "asks" ? "asks" : undefined)) : undefined
  const version = viewedFile?.number ?? failedTake?.number
  const viewedTake = version === undefined ? undefined : versionIn(view.asset, version)
  // An Edit is never written as a take: what it shows is its cut, its versions joined from it (cl-957).
  const writing = isDraftMode(view) && !watched(view) && !view.asset?.timeline
  const canDownload = Boolean(!writing && !store.chatOf(name) && !failedTake && viewedFile && downloadable(viewedFile) && store.projectId)
  const downloadFilename = version !== undefined ? `${view.localName}.${version}` : view.localName
  // A render on its way says how between its name and its picture, large, and covers none of it (Paul, 11-12).
  const onItsWay = view.asset?.standing === "making" || Boolean(view.ui.queued) || isRenderAsked(view)
  // What its runs said (a slow run, a hot GPU: cl-913), as an open box's head says it: a compact warning pill that shows the lines.
  // What the run of the take in view said is a line of its own under it, but not in a chat, whose answers have a place of their own.
  const said = writing || failedTake || store.chatOf(name) ? [] : view.asset?.prefixes?.find((held) => held.number === version)?.said ?? []
  const lacks = lookupTool(tools, view.asset?.tool, view.asset?.kind)?.lacks_cozy
  // A box without a model says so by asking for one.
  const warnings = (view.asset && !view.asset.tool && wantsModel(view.asset) ? [] : view.ui.warnings ?? []).filter((warning) => !said.some((line) => warning.endsWith(line)))
  const missingCount = view.asset?.missing?.length ?? 0
  const warningLabel = missingCount > 0 && warnings.length <= missingCount
    ? `${missingCount} missing ${missingCount === 1 ? "ref" : "refs"}`
    : `${warnings.length} ${warnings.length === 1 ? "warning" : "warnings"}`
  const cancelRename = () => {
    store.cancelName(name)
    requestAnimationFrame(() => nameButton.current?.focus({ preventScroll: true }))
  }
  const runFace = !store.chatOf(name) && view.asset?.rendering == null && !view.asset?.timeline && (onItsWay || arriving !== undefined ? <RunFace view={view} name={name} number={onItsWay ? makingRun(view) : arriving} above /> : spoke?.name === name && view.asset?.prefixes?.some((held) => held.run === spoke.run && !held.failure) && <RunDone view={view} number={spoke.run} />)
  return (
    <section ref={element} {...dropping} className={`focus-viewport ${framed ? "framed" : ""}`} aria-label="Focused asset" data-focused-asset={name} data-entering={entering || undefined}
      onContextMenu={(event) => {
        if ((event.target as Element).closest("input, textarea, [contenteditable]")) return
        event.preventDefault()
        // On a finished take it's the take's menu; what's done with the box is on the canvas.
        store.menu.set({ name, number: framed && !edits && !writing && !failedTake ? version : undefined, x: event.clientX, y: event.clientY })
      }}>
      <header className="focus-heading">
        <button type="button" className="tb" aria-label="Back to canvas" onClick={onClose}><Icon name="back" />{framed ? "Canvas" : "Back to canvas"}</button>
        {backTo && <button type="button" className="tb" title="Back to the timeline it stands on" onClick={() => store.ports.openHere(backTo)}><Icon name="back" />{backTo}</button>}
        <div className="focus-title">
          {view.ui.draftName === undefined && <StateDot state={viewState(view)} unseen={view.asset?.unseen?.length ?? 0} noun={view.asset?.noun ?? "take"} />}
          {view.ui.draftName !== undefined ? (
            <NameField name={name} draft={view.ui.draftName} onCancel={cancelRename} />
          ) : (
            <button ref={nameButton} type="button" className="focus-name" aria-label="Rename box" title="Rename (F2)" onClick={() => store.openName(name)}>
              <span className="focus-name-text">{view.localName}</span>
              <Icon name="edit" />
            </button>
          )}
          {/* Which take it is, a picture's or a video's: being written, unified `vN · Draft` matching the rail (Owner decision 2026-12-18). */}
          {!framed && (view.asset?.kind === "image" || view.asset?.kind === "video") && (() => {
            const scope = view.asset.fields?.character ? takeScope(view) : null
            const activeLook = scope?.look
            const activeDraft = !activeLook && writing && draftState.activeDraftId
              ? draftState.drafts.find((draft) => draft.id === draftState.activeDraftId) ?? null
              : null
            const scopedVersions = activeLook ? scope.versions : (view.asset.prefixes ?? [])
            const hasSucceeded = Boolean(scopedVersions.some((held) => !held.failure))
            const lookPending = activeLook
              ? takingOf(view).filter((take) => (take.characterLook ?? "default") === activeLook.id)
              : []
            const watch = watched(view)
            const lookOnItsWay = activeLook
              ? Boolean(lookPending.length || (onItsWay && !takingOf(view).length) || (onItsWay && watch && watch.number === undefined))
              : onItsWay
            const statusText = writing
              ? activeDraft
                ? `v${activeDraft.number} · Draft`
                : hasSucceeded || (!activeLook && Boolean(view.asset.sha256)) || lookOnItsWay
                  ? "New take"
                  : null
              : failedTake
                ? `v${failedTake.number} · Failed`
                : version !== undefined
                  ? `v${version}`
                  : lookOnItsWay
                    ? view.ui.noRoom || view.ui.noMachine || view.ui.asks || view.ui.waiting
                      ? "Waiting"
                      : "Rendering"
                    : null
            const oneLook = Boolean(scope) && (characterOf(valueIn(view, "character"))?.looks.length ?? 0) < 2
            const labelText = activeLook && !oneLook ? (statusText ? `${activeLook.name} · ${statusText}` : activeLook.name) : statusText
            return labelText ? (
              <span className={`focus-version-label ${writing ? "writing" : failedTake ? "failed" : ""}`} aria-label="Take">
                {labelText}
              </span>
            ) : null
          })()}
          {!framed && !writing && !failedTake && viewedTake && <UpscaleSign name={name} take={viewedTake} />}
          {warnings.length > 0 && (
            <span className="focus-warning-wrap">
              <button
                type="button"
                className="iconb warned focus-warning-pill"
                aria-label="Warnings"
                aria-expanded={Boolean(view.ui.warned)}
                title={noHash(warnings.join("\n"))}
                onClick={() => store.patchUi(name, { warned: !view.ui.warned })}
              >
                <Icon name="warning" />
                <span>{warningLabel}</span>
              </button>
              {!view.ui.warned && (
                <div className="focus-warning-tooltip" role="tooltip">
                  {warnings.map((warning) => (
                    <p key={warning}>{noHash(warning)}</p>
                  ))}
                </div>
              )}
            </span>
          )}
        </div>
        {!timeline && !backTo && makesShots(view.asset) && !failedTake && !watched(view) && !onItsWay && (
          <OntoTimeline name={name} view={view} />
        )}
        {timeline && !planned && isNewVideo(view) && (
          <button type="button" className="tb onto-timeline" title="Writes this video as one prompt" onClick={() => store.patchUi(name, { newTimeline: false })}>Back to the prompt</button>
        )}
        {video && (
          <>
            <div
              className="video-focus-tabs canvas-control"
              role="tablist"
              aria-label="Video workspace"
              onKeyDown={(e) => {
                if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
                  e.preventDefault()
                  const next = focusTab === "video" ? "chat" : "video"
                  store.setFocusTab(name, next)
                  const nextBtn = e.currentTarget.querySelector<HTMLButtonElement>(`#tab-${next}`)
                  nextBtn?.focus()
                }
              }}
            >
              <button
                id="tab-video"
                type="button"
                role="tab"
                className="video-focus-tab"
                aria-selected={focusTab === "video"}
                aria-controls="panel-video"
                tabIndex={focusTab === "video" ? 0 : -1}
                onClick={() => store.setFocusTab(name, "video")}
              >
                <span>Video</span>
                <span className="tab-badge-slot" aria-hidden={!videoBadge}>
                  {videoBadge === "working" && (
                    <span className="tab-badge-dot working" title="Shots are rendering on GPU" />
                  )}
                  {videoBadge === "updated" && (
                    <span className="tab-badge-dot updated" title="Timeline updated" />
                  )}
                </span>
              </button>
              <button
                id="tab-chat"
                type="button"
                role="tab"
                className="video-focus-tab"
                aria-selected={focusTab === "chat"}
                aria-controls="panel-chat"
                tabIndex={focusTab === "chat" ? 0 : -1}
                onClick={() => store.setFocusTab(name, "chat")}
              >
                <span>Chat</span>
                <span className="tab-badge-slot" aria-hidden={!chatBadge}>
                  {chatBadge === "working" && (
                    <span className="tab-badge-dot working" title="Qwen-4 Director is working" />
                  )}
                  {chatBadge === "asks" && (
                    <span className="tab-badge-asks" title="Qwen-4 has a question or render request">1</span>
                  )}
                  {chatBadge === "updated" && (
                    <span className="tab-badge-dot chat-updated" title="New Director reply" />
                  )}
                </span>
              </button>
            </div>
            {(qualityField || turboField) && (
              <div className="video-minimal-controls canvas-control" role="group" aria-label="Video quality settings">
                {qualityField && qualityField.options && qualityField.options.length > 0 && (
                  <label className="video-minimal-control">
                    <span>Quality</span>
                    <select
                      aria-label="Quality"
                      value={String(qualityValue)}
                      onChange={(e) => void store.setField(name, "quality", e.target.value)}
                    >
                      {qualityField.options.map((opt) => (
                        <option key={String(opt)} value={String(opt)}>
                          {optionWord(qualityField, opt)}
                        </option>
                      ))}
                    </select>
                  </label>
                )}
                {turboField && (
                  <label className="video-minimal-control">
                    <span>Turbo</span>
                    <input
                      type="checkbox"
                      role="switch"
                      aria-label="Turbo"
                      checked={turboValue}
                      onChange={(e) => void store.setField(name, "turbo", e.target.checked)}
                    />
                  </label>
                )}
              </div>
            )}
          </>
        )}
        {!framed && canDownload && viewedFile && store.projectId && (
          <button
            type="button"
            className="tb"
            aria-label="Download"
            onClick={() => client.download(client.file(store.projectId!, viewedFile.path), downloadFilename)}
          >
            <Icon name="download" />
            {video && valueIn(view, "video_timeline") ? "Download take" : "Download"}
          </button>
        )}
        {!framed && !writing && !failedTake && actionsOn(view, tools).length > 0 && (
          <button
            type="button"
            className="tb focus-more"
            aria-label="What can be done with this take"
            title="What can be done with it"
            aria-haspopup="menu"
            onClick={(event) => {
              const at = event.currentTarget.getBoundingClientRect()
              store.menu.set({ name, x: at.left, y: at.bottom + 6 })
            }}
          >
            <Icon name="more" />
          </button>
        )}
        {!framed && !writing && !failedTake && version !== undefined && view.asset && !view.asset.timeline && <CompareButton view={view} number={version} />}
        {framed && <div className="focus-run">{runFace}</div>}
        <div className="focus-heading-actions" ref={setActionsSlot} />
      </header>
      {!framed && runFace}
      <AnimatePresence initial={false}>
        {view.ui.warned && warnings.length > 0 && (
          <m.div
            key="focus-warnings"
            className="focus-warnings"
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={ACCORDION_TRANSITION}
            style={{ overflow: "hidden" }}
          >
            <div className="warned-lines focus-warnings-inner">
              {warnings.map((warning) => (
                <p key={warning}>{noHash(warning)}</p>
              ))}
            </div>
          </m.div>
        )}
      </AnimatePresence>
      {!store.chatOf(name) && !failedTake && <WhyItFailed view={view} name={view.localName} />}
      <div className="focus-body"><FocusedCard name={name} actionsSlot={actionsSlot} /></div>
      {said.map((line) => <p key={line} className="muted focus-said">{noHash(line)}</p>)}
      {lacks && <p className="muted focus-said focus-lacks">Its tool says it needs {lacks}; you have {status.version.split("+")[0]}.</p>}
      {veil && <div className="dropveil" />}
    </section>
  )
}

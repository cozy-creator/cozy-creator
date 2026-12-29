import type { Asset, Run, With } from "../../api/calcifer"
import { settled } from "../../panels/runs/words"
import {
  EMPTY_SET,
  NOT_YET,
  QUIET_RENDER,
  glimpseOf,
  optimisticTakesOf,
  suppressedTakesOf,
  watchTakeOf,
  type GlimpseFrame,
  type MutationSeq,
  type OptimisticTake,
  type RenderOverlay,
} from "./types"

/** Whether a completed run still has outputs actively downloading to this computer (excludes remote `stays` outputs). */
export function hasArrivingOutput(run?: Run): boolean {
  return Boolean(run?.status === "completed" && run.output.some((item) => !item.stays && !item.checkpoint && !item.url))
}

export function glimpseFromRun(run: Run): GlimpseFrame | undefined {
  if (run.status === "canceled" || run.status === "failed") return undefined
  const shown = [...(run.output ?? [])]
    .reverse()
    .find((item) => Boolean(item.url) && /^(image|video)\//.test(item.media_type))
  if (!shown) return undefined
  return {
    run: run.id,
    number: run.number,
    output: shown.name,
    index: shown.index,
    rev: shown.rev,
    media: shown.media_type.split("/")[0],
    label: shown.label,
    sha256: shown.sha256 ?? undefined,
  }
}

function sameGlimpse(a: GlimpseFrame | undefined, b: GlimpseFrame | undefined): boolean {
  if (a === b) return true
  if (!a || !b) return false
  return (
    a.run === b.run &&
    a.number === b.number &&
    a.output === b.output &&
    a.index === b.index &&
    a.rev === b.rev &&
    a.media === b.media &&
    a.label === b.label &&
    a.sha256 === b.sha256
  )
}

function withSuppressed(set: ReadonlySet<string>, id: string): ReadonlySet<string> {
  if (set.has(id)) return set
  const next = new Set(set)
  next.add(id)
  return next
}

function withoutSuppressed(set: ReadonlySet<string>, id: string): ReadonlySet<string> {
  if (!set.has(id)) return set
  const next = new Set(set)
  next.delete(id)
  return next
}

function normalizeQuietOrQueued(
  takes: ReadonlyArray<OptimisticTake>,
  watchTakeId: string | undefined,
  askSeq: MutationSeq | null,
  canceling: boolean,
  suppressedTakes: ReadonlySet<string>,
): RenderOverlay {
  if (!takes.length && watchTakeId === undefined && askSeq === null && !canceling) {
    return suppressedTakes.size ? { kind: "quiet", suppressedTakes } : QUIET_RENDER
  }
  return { kind: "queued", takes, watchTakeId, askSeq, canceling, suppressedTakes }
}

export function addOptimisticTake(
  render: RenderOverlay,
  takeId: string,
  characterLook?: string,
  createdAt?: number,
  made?: With,
): RenderOverlay {
  const existing = render.kind === "queued" || render.kind === "streaming" ? render.takes : []
  if (existing.some((t) => t.id === takeId)) return render
  const takes = [
    ...existing,
    {
      id: takeId,
      ackSeq: null,
      ...(characterLook ? { characterLook } : {}),
      ...(createdAt !== undefined ? { createdAt } : {}),
      ...(made ? { with: made } : {}),
    },
  ]
  const suppressed = withoutSuppressed(render.suppressedTakes, takeId)
  if (render.kind === "streaming") return { ...render, takes, suppressedTakes: suppressed }
  return {
    kind: "queued",
    takes,
    watchTakeId: render.kind === "queued" ? render.watchTakeId : undefined,
    askSeq: render.kind === "queued" ? render.askSeq : null,
    canceling: false,
    suppressedTakes: suppressed,
  }
}

export function startRenderOverlay(
  render: RenderOverlay,
  opts: { takeId?: string; watchTakeId?: string; characterLook?: string; createdAt?: number },
): RenderOverlay {
  const existing = render.kind === "queued" || render.kind === "streaming" ? render.takes : []
  const takes =
    opts.takeId && !existing.some((t) => t.id === opts.takeId)
      ? [
          ...existing,
          {
            id: opts.takeId,
            ackSeq: null,
            ...(opts.characterLook ? { characterLook: opts.characterLook } : {}),
            ...(opts.createdAt !== undefined ? { createdAt: opts.createdAt } : {}),
          },
        ]
      : existing
  const suppressed = opts.takeId ? withoutSuppressed(render.suppressedTakes, opts.takeId) : render.suppressedTakes
  const watch = opts.watchTakeId !== undefined ? opts.watchTakeId : render.kind === "queued" || render.kind === "streaming" ? render.watchTakeId : undefined
  return {
    kind: "queued",
    takes,
    watchTakeId: watch,
    askSeq: NOT_YET,
    canceling: false,
    suppressedTakes: suppressed,
  }
}

export function ackRenderOverlay(
  render: RenderOverlay,
  opts: { takeId?: string; ackSeq?: MutationSeq },
): RenderOverlay {
  const existing = render.kind === "queued" || render.kind === "streaming" ? render.takes : []
  const takes = opts.takeId
    ? opts.ackSeq === undefined
      ? existing.filter((t) => t.id !== opts.takeId)
      : existing.map((t) => (t.id === opts.takeId ? { ...t, ackSeq: opts.ackSeq! } : t))
    : existing
  const prevWatch = render.kind === "queued" || render.kind === "streaming" ? render.watchTakeId : undefined
  const watchTakeId = opts.ackSeq === undefined && opts.takeId && prevWatch === opts.takeId ? undefined : prevWatch
  const askSeq = opts.ackSeq ?? null
  if (render.kind === "streaming") {
    return { ...render, takes, watchTakeId }
  }
  return normalizeQuietOrQueued(
    takes,
    watchTakeId,
    askSeq,
    render.kind === "queued" ? render.canceling : false,
    render.suppressedTakes,
  )
}

export function watchTakeOverlay(render: RenderOverlay, takeId: string, runNumber?: number): RenderOverlay {
  const takes = render.kind === "queued" || render.kind === "streaming" ? render.takes : []
  if (runNumber !== undefined) {
    return {
      kind: "streaming",
      runNumber,
      takes,
      watchTakeId: takeId,
      glimpse: undefined,
      canceling: render.kind === "streaming" || render.kind === "queued" ? render.canceling : false,
      suppressedTakes: render.suppressedTakes,
    }
  }
  return {
    kind: "queued",
    takes,
    watchTakeId: takeId,
    askSeq: render.kind === "queued" ? render.askSeq : null,
    canceling: render.kind === "queued" ? render.canceling : false,
    suppressedTakes: render.suppressedTakes,
  }
}

export function clearWatchOverlay(render: RenderOverlay): RenderOverlay {
  if (render.kind === "streaming") return { ...render, watchTakeId: undefined }
  if (render.kind === "queued") {
    return normalizeQuietOrQueued(render.takes, undefined, render.askSeq, render.canceling, render.suppressedTakes)
  }
  return render
}

export function clearCancelingOverlay(render: RenderOverlay): RenderOverlay {
  if (render.kind === "streaming") return { ...render, canceling: false }
  if (render.kind === "queued") {
    return normalizeQuietOrQueued(render.takes, render.watchTakeId, render.askSeq, false, render.suppressedTakes)
  }
  return render
}

export function cancelTakeOptimistic(
  render: RenderOverlay,
  opts: { takeId?: string; clearWatch: boolean; isSoleWork: boolean; runNumber?: number },
): RenderOverlay {
  const existing = render.kind === "queued" || render.kind === "streaming" ? render.takes : []
  const takes = opts.takeId ? existing.filter((t) => t.id !== opts.takeId) : existing
  const suppressed = opts.takeId ? withSuppressed(render.suppressedTakes, opts.takeId) : render.suppressedTakes
  const prevWatch = render.kind === "queued" || render.kind === "streaming" ? render.watchTakeId : undefined
  const watchTakeId = opts.clearWatch ? undefined : prevWatch
  const canceling = opts.isSoleWork || (render.kind === "streaming" || render.kind === "queued" ? render.canceling : false)

  if (render.kind === "streaming") {
    return { ...render, takes, watchTakeId, canceling, suppressedTakes: suppressed }
  }
  if (opts.runNumber !== undefined && canceling) {
    return {
      kind: "streaming",
      runNumber: opts.runNumber,
      takes,
      watchTakeId,
      glimpse: undefined,
      canceling: true,
      suppressedTakes: suppressed,
    }
  }
  return normalizeQuietOrQueued(
    takes,
    watchTakeId,
    render.kind === "queued" ? render.askSeq : null,
    canceling,
    suppressed,
  )
}

export function revertCancelTakeOverlay(
  render: RenderOverlay,
  opts: {
    takeId?: string
    wasWatch?: string
    removedTake?: OptimisticTake
    priorCanceling: boolean
    runSettled: boolean
  },
): RenderOverlay {
  const existing = render.kind === "queued" || render.kind === "streaming" ? render.takes : []
  const takes =
    opts.removedTake && !opts.runSettled && !existing.some((t) => t.id === opts.removedTake!.id)
      ? [...existing, opts.removedTake]
      : existing
  const suppressed = opts.takeId ? withoutSuppressed(render.suppressedTakes, opts.takeId) : render.suppressedTakes
  const prevWatch = render.kind === "queued" || render.kind === "streaming" ? render.watchTakeId : undefined
  const watchTakeId =
    opts.wasWatch !== undefined && prevWatch === undefined && !opts.runSettled ? opts.wasWatch : prevWatch
  const prevCanceling = render.kind === "streaming" || render.kind === "queued" ? render.canceling : false
  const canceling = !opts.priorCanceling && prevCanceling ? false : prevCanceling

  if (render.kind === "streaming") {
    return { ...render, takes, watchTakeId, canceling, suppressedTakes: suppressed }
  }
  return normalizeQuietOrQueued(
    takes,
    watchTakeId,
    render.kind === "queued" ? render.askSeq : null,
    canceling,
    suppressed,
  )
}

export function cancelRenderOptimistic(
  render: RenderOverlay,
  opts: { busy: boolean; clearWatch: boolean; runNumber?: number },
): RenderOverlay {
  const prevWatch = render.kind === "queued" || render.kind === "streaming" ? render.watchTakeId : undefined
  const watchTakeId = opts.clearWatch ? undefined : prevWatch
  if (opts.runNumber !== undefined && opts.busy) {
    return {
      kind: "streaming",
      runNumber: opts.runNumber,
      takes: [],
      watchTakeId,
      glimpse: render.kind === "streaming" ? render.glimpse : undefined,
      canceling: true,
      suppressedTakes: render.suppressedTakes,
    }
  }
  return normalizeQuietOrQueued([], watchTakeId, null, opts.busy, render.suppressedTakes)
}

export function reconcileRenderFromRun(
  render: RenderOverlay,
  run: Run,
  opts: {
    making: readonly number[]
    watchedRun?: number
    shownAbsent: boolean
    currentRunNumber?: number
  },
): { render: RenderOverlay; nextRun?: Run; updateRun: boolean } {
  // One that no machine took goes back to where it waited (cl-1799): its take is still the one that's looked at.
  const terminal = run.status === "canceled" || (run.status === "failed" && run.reason?.code !== "render_unsent")
  let nextRender = render
  if (opts.watchedRun === run.number && terminal) {
    nextRender = clearWatchOverlay(nextRender)
  }

  const prevGlimpse = glimpseOf({ render: nextRender } as { render: RenderOverlay } as never)
  const takes = optimisticTakesOf({ render: nextRender } as never)
  const watchTakeId = watchTakeOf({ render: nextRender } as never)
  const suppressed = suppressedTakesOf({ render: nextRender } as never)

  // Once a run leaves `making`: keep its glimpse while its absent version is downloading OR has
  // already exported locally (`glimpseFromRun(run)`) before `project.changed` clears `shownAbsent`;
  // when completed with no owed outputs and no local URL (e.g. remote `stays` output), clear immediately.
  if (!opts.making.length) {
    const localGlimpse = run.status === "completed" ? glimpseFromRun(run) : undefined
    if (prevGlimpse?.number === run.number || (opts.currentRunNumber === run.number && opts.shownAbsent && Boolean(localGlimpse))) {
      if (run.status === "completed" && !hasArrivingOutput(run) && !localGlimpse && opts.shownAbsent) {
        return {
          render: normalizeQuietOrQueued(takes, watchTakeId, null, false, suppressed),
          nextRun: undefined,
          updateRun: true,
        }
      }
      if (hasArrivingOutput(run) || (opts.shownAbsent && Boolean(localGlimpse))) {
        const kept = localGlimpse && !sameGlimpse(localGlimpse, prevGlimpse) ? localGlimpse : (prevGlimpse ?? localGlimpse)
        return {
          render: { kind: "arriving", runNumber: run.number, glimpse: kept, suppressedTakes: suppressed },
          nextRun: run,
          updateRun: true,
        }
      }
      if (terminal) {
        return {
          render: normalizeQuietOrQueued(takes, watchTakeId, null, false, suppressed),
          nextRun: run,
          updateRun: true,
        }
      }
      return { render: nextRender, updateRun: false }
    }
    if (opts.currentRunNumber === run.number && terminal) {
      return {
        render: normalizeQuietOrQueued(takes, watchTakeId, null, false, suppressed),
        nextRun: run,
        updateRun: true,
      }
    }
  }

  const targetRun = opts.watchedRun ?? (opts.making.length ? Math.min(...opts.making) : undefined)
  if (run.number !== targetRun) {
    return { render: nextRender, updateRun: false }
  }

  const soleMaking = !opts.making.length || opts.making.every((n) => n === run.number)
  if (terminal) {
    const keepCanceling =
      !soleMaking && opts.currentRunNumber !== run.number
        ? nextRender.kind === "streaming" || nextRender.kind === "queued"
          ? nextRender.canceling
          : false
        : false
    return {
      render: normalizeQuietOrQueued(takes, watchTakeId, null, keepCanceling, suppressed),
      nextRun: run,
      updateRun: true,
    }
  }

  const nextGlimpse = glimpseFromRun(run) ?? prevGlimpse
  const canceling =
    nextRender.kind === "streaming" || nextRender.kind === "queued"
      ? nextRender.canceling && !settled(run)
      : false
  return {
    render: {
      kind: "streaming",
      runNumber: run.number,
      takes,
      watchTakeId,
      glimpse: nextGlimpse,
      canceling,
      suppressedTakes: suppressed,
    },
    nextRun: run,
    updateRun: true,
  }
}

export function reconcileRenderFromSnapshot(
  render: RenderOverlay,
  asset: Asset,
  opts: {
    /** The project's revision `asset`, and what's queued, are from. */
    rowSeq: MutationSeq
    queued: boolean
    here: boolean
    madeHere: boolean
    prevAsset?: Asset
    prevRun?: Run
    latestRun?: Run
    /** The first of `asset.making`, once it's read. */
    makingRun?: Run
  },
): {
  render: RenderOverlay
  nextRun: Run | undefined
  updateRun: boolean
  slid?: number
  viewedChange?: { set: true; value: number | undefined }
  clearVideoDraftMode: boolean
  answeredAsk: boolean
} {
  const listed = new Set([
    ...(asset.takes ?? []).map((t) => t.id),
    ...(asset.prefixes ?? []).map((p) => p.id).filter((x): x is string => Boolean(x)),
  ])

  const prevTakes = render.kind === "queued" || render.kind === "streaming" ? render.takes : []
  const takes = prevTakes.filter((t) => !listed.has(t.id) && (t.ackSeq === null || t.ackSeq > opts.rowSeq))

  const suppressed = new Set<string>()
  for (const id of render.suppressedTakes) {
    if (asset.takes?.some((t) => t.id === id)) suppressed.add(id)
  }

  const prevAskSeq = render.kind === "queued" ? render.askSeq : null
  const answeredAsk = prevAskSeq !== null && prevAskSeq <= opts.rowSeq
  const askSeq = answeredAsk ? null : prevAskSeq

  let canceling = render.kind === "streaming" || render.kind === "queued" ? render.canceling : false
  if (canceling && !asset.making?.length && !asset.takes?.length && !opts.queued && asset.standing !== "making") {
    canceling = false
  }

  let watchTakeId = render.kind === "queued" || render.kind === "streaming" ? render.watchTakeId : undefined
  let glimpse = render.kind === "streaming" || render.kind === "arriving" ? render.glimpse : undefined
  let nextRun = opts.prevRun
  let updateRun = false
  let slid: number | undefined
  let viewedChange: { set: true; value: number | undefined } | undefined
  let clearVideoDraftMode = false

  const latestSucceeded = (candidate?: Asset) => [...(candidate?.prefixes ?? [])].reverse().find((version) => !version.failure)
  const matchingImageGlimpse = (
    latest: NonNullable<Asset["prefixes"]>[number] | undefined,
    latestRun?: Run,
  ): GlimpseFrame | undefined => {
    if (!latest?.main?.absent || latestRun?.status !== "completed") return undefined
    const candidate = glimpseFromRun(latestRun)
    if (!candidate || candidate.media !== "image" || latest.run !== candidate.number) return undefined
    if (candidate.sha256 && latest.main.sha256 && candidate.sha256 !== latest.main.sha256) return undefined
    return candidate
  }

  if (opts.prevAsset !== asset) {
    const latest = latestSucceeded(asset)
    const prevLatest = latestSucceeded(opts.prevAsset)
    const newest = latest?.number
    const latestGlimpse = matchingImageGlimpse(latest, opts.latestRun)
    const latestArriving = Boolean(latest?.main?.absent && (hasArrivingOutput(opts.latestRun) || Boolean(latestGlimpse)))

    if (!asset.making?.length) {
      const keepCancelingRun = Boolean(canceling && asset.standing === "making" && opts.prevRun && !settled(opts.prevRun))
      nextRun = latestArriving ? opts.latestRun : keepCancelingRun ? opts.prevRun : undefined
      updateRun = nextRun !== opts.prevRun
    } else if (!opts.prevRun || !asset.making.includes(opts.prevRun.number)) {
      nextRun = opts.makingRun
      updateRun = true
    }
    if (latest && newest && newest !== prevLatest?.number && opts.prevAsset) {
      slid = newest
      if (!latestArriving || (glimpse && latest.run !== glimpse.number)) {
        glimpse = undefined
      }
    } else if (glimpse && latest && latest.run === glimpse.number && (!latest.main?.absent || !latestArriving)) {
      glimpse = undefined
    }
    if (!glimpse && latestArriving && latestGlimpse && latest?.run === latestGlimpse.number) {
      glimpse = latestGlimpse
    }

    // Reconcile watched take
    if (watchTakeId !== undefined) {
      if (!opts.here && !asset.takes?.length && !takes.length && !opts.queued && askSeq === null) {
        watchTakeId = undefined
      } else {
        const version = opts.here ? asset.prefixes?.find((p) => p.id === watchTakeId) : undefined
        if (version?.failure) {
          watchTakeId = undefined
        } else {
          const landedNumber =
            version?.number !== undefined
              ? version.number
              : opts.here && opts.madeHere && (newest ?? 0) > (prevLatest?.number ?? 0)
                ? newest
                : undefined
          if (landedNumber !== undefined) {
            watchTakeId = undefined
            viewedChange = { set: true, value: landedNumber === asset.version ? undefined : landedNumber }
            if (asset.kind === "video") clearVideoDraftMode = true
          }
        }
      }
    }
  }
  // Gone without a version: it made nothing, which leaves the box just as it was before it.
  if (watchTakeId !== undefined && !listed.has(watchTakeId) && !takes.some((t) => t.id === watchTakeId)) watchTakeId = undefined

  const making = asset.making ?? []
  const latest = latestSucceeded(asset)
  const latestGlimpse = matchingImageGlimpse(latest, opts.latestRun)
  const latestArriving = Boolean(latest?.main?.absent && (hasArrivingOutput(opts.latestRun) || Boolean(latestGlimpse)))

  let nextRender: RenderOverlay
  if (making.length) {
    const runNumber = Math.min(...making)
    nextRender = {
      kind: "streaming",
      runNumber,
      takes,
      watchTakeId,
      glimpse,
      canceling,
      suppressedTakes: suppressed.size ? suppressed : EMPTY_SET,
    }
  } else if (latestArriving && opts.latestRun) {
    nextRender = {
      kind: "arriving",
      runNumber: opts.latestRun.number,
      glimpse,
      suppressedTakes: suppressed.size ? suppressed : EMPTY_SET,
    }
  } else {
    nextRender = normalizeQuietOrQueued(
      takes,
      watchTakeId,
      askSeq,
      canceling,
      suppressed.size ? suppressed : EMPTY_SET,
    )
  }

  return { render: nextRender, nextRun, updateRun, slid, viewedChange, clearVideoDraftMode, answeredAsk }
}

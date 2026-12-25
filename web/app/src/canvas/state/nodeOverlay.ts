import type { Asset } from "../../api/calcifer"
import { same } from "../words"
import {
  EMPTY_SET,
  EMPTY_WRITE,
  NOT_YET,
  hasKeys,
  isWriteStateEmpty,
  type GoneSnapshot,
  type MutationSeq,
  type NodeId,
  type NodeOverlay,
  type OverlayPatch,
  type PendingWriteState,
  type Placing,
} from "./types"

export type OverlayEvent =
  | {
      readonly type: "user_create"
      readonly tempId: NodeId
      readonly localName: string
      readonly initialAsset?: Asset
      readonly placing?: Placing
      readonly landedFile?: { readonly sha256: string; readonly field: string }
    }
  | {
      readonly type: "user_rename"
      readonly fromName: string
      readonly toName: string
      readonly currentServerName: string | null
      readonly baseRev: string | null
    }
  | {
      readonly type: "user_draft"
      readonly field: string
      readonly value: unknown
      readonly baseRev: string | null
    }
  | {
      readonly type: "user_discard_draft"
      readonly field: string
    }
  | {
      readonly type: "user_write"
      readonly fields: Readonly<Record<string, unknown>>
      readonly baseRev: string | null
    }
  | {
      readonly type: "user_overlay_patch"
      readonly patchId: number
      readonly row: Readonly<Partial<Asset>>
      readonly adds?: number
      readonly baseRev: string | null
    }
  | {
      readonly type: "user_prune_fields"
      readonly fields: ReadonlySet<string>
    }
  | {
      readonly type: "user_clear_write"
    }
  | {
      readonly type: "user_delete"
      readonly serverName: string
      readonly snapshot: GoneSnapshot
      readonly startedSeq: MutationSeq
      readonly baseRev: string | null
    }
  | {
      readonly type: "user_undo_restore"
      readonly tempId: NodeId
      readonly snapshot: GoneSnapshot
    }
  | {
      readonly type: "server_ack"
      readonly op: "create" | "rename" | "write" | "patch" | "delete"
      readonly ackSeq: MutationSeq
      readonly serverName?: string
      readonly etag?: string
      readonly patchId?: number
      readonly landedFile?: { readonly sha256: string; readonly field: string }
    }
  | {
      readonly type: "server_snapshot"
      readonly present: boolean
      readonly asset?: Asset
      readonly prevAssetEtag?: string | null
      readonly snapshotSeq: MutationSeq
      /** When this very row was read. */
      readonly rowSeq: MutationSeq
      readonly wholeSnapshotSeq: MutationSeq
      readonly oldNamePresent?: boolean
      readonly oldNameReusedByOther?: boolean
    }
  | {
      readonly type: "server_error"
      readonly op: "create" | "rename" | "write" | "patch" | "delete"
      readonly error: unknown
      readonly message?: string
      readonly failedFields?: Readonly<Record<string, unknown>>
      readonly patchId?: number
      readonly revertedToServerName?: string
      readonly fallbackSeq?: MutationSeq
    }

export type OverlayEffect =
  | { readonly type: "remove_node"; readonly id: NodeId }
  | { readonly type: "restore_node"; readonly snapshot: GoneSnapshot }
  | {
      readonly type: "reconcile_asset"
      readonly id: NodeId
      readonly asset: Asset
      readonly mine: boolean
      readonly runTypedOver: boolean
    }
  | { readonly type: "commit_server_name"; readonly id: NodeId; readonly serverName: string }
  | { readonly type: "revert_local_name"; readonly id: NodeId; readonly toName: string }
  | { readonly type: "read_whole_project" }
  | { readonly type: "notify_error"; readonly message: string; readonly error: unknown }

export interface OverlayTransitionResult {
  readonly overlay: NodeOverlay
  readonly effects: ReadonlyArray<OverlayEffect>
  readonly dropRecord?: boolean
}

function assertNever(value: never): never {
  throw new Error(`Unhandled NodeOverlay transition: ${JSON.stringify(value)}`)
}

function addToSet(set: ReadonlySet<string>, value: string): ReadonlySet<string> {
  if (set.has(value)) return set
  const next = new Set(set)
  next.add(value)
  return next
}

function overlayFromWrite(w: PendingWriteState): NodeOverlay {
  return isWriteStateEmpty(w) ? { kind: "idle" } : { kind: "writing", ...w }
}

function toPendingWrite(overlay: NodeOverlay): PendingWriteState | undefined {
  switch (overlay.kind) {
    case "writing":
      return {
        patches: overlay.patches,
        fieldDrafts: overlay.fieldDrafts,
        sentFields: overlay.sentFields,
        inFlightCount: overlay.inFlightCount,
        baseRev: overlay.baseRev,
        ownEtags: overlay.ownEtags,
        lastOwnEtag: overlay.lastOwnEtag,
        seq: overlay.seq,
      }
    case "creating":
      if (overlay.pendingWrite) {
        if (overlay.ackEtag && !overlay.pendingWrite.ownEtags.has(overlay.ackEtag)) {
          return {
            ...overlay.pendingWrite,
            ownEtags: addToSet(overlay.pendingWrite.ownEtags, overlay.ackEtag),
            lastOwnEtag: overlay.pendingWrite.lastOwnEtag ?? overlay.ackEtag,
          }
        }
        return overlay.pendingWrite
      }
      if (overlay.ackEtag) {
        return {
          ...EMPTY_WRITE,
          ownEtags: new Set([overlay.ackEtag]),
          lastOwnEtag: overlay.ackEtag,
        }
      }
      return undefined
    case "renaming":
      return overlay.pendingWrite
    case "idle":
    case "deleting":
      return undefined
  }
}

function applyWriteMutation(
  current: PendingWriteState,
  event: Extract<
    OverlayEvent,
    | { type: "user_draft" }
    | { type: "user_discard_draft" }
    | { type: "user_write" }
    | { type: "user_overlay_patch" }
    | { type: "user_prune_fields" }
    | { type: "user_clear_write" }
    | { type: "server_ack" }
    | { type: "server_error" }
  >,
): PendingWriteState {
  switch (event.type) {
    case "user_draft":
      return {
        ...current,
        baseRev: current.baseRev ?? event.baseRev,
        fieldDrafts: { ...current.fieldDrafts, [event.field]: event.value },
      }
    case "user_discard_draft": {
      if (!(event.field in current.fieldDrafts)) return current
      const { [event.field]: _, ...rest } = current.fieldDrafts
      return { ...current, fieldDrafts: rest }
    }
    case "user_write": {
      const nextDrafts: Record<string, unknown> = {}
      for (const [k, v] of Object.entries(current.fieldDrafts)) {
        if (!(k in event.fields)) nextDrafts[k] = v
      }
      return {
        ...current,
        baseRev: current.baseRev ?? event.baseRev,
        fieldDrafts: nextDrafts,
        sentFields: { ...current.sentFields, ...event.fields },
        inFlightCount: current.inFlightCount + 1,
        seq: NOT_YET,
      }
    }
    case "user_overlay_patch": {
      const nextPatch: OverlayPatch = { id: event.patchId, row: event.row, seq: NOT_YET, adds: event.adds }
      return {
        ...current,
        baseRev: current.baseRev ?? event.baseRev,
        patches: [...current.patches, nextPatch],
      }
    }
    case "user_prune_fields": {
      if (!hasKeys(current.sentFields) || !event.fields.size) return current
      const nextSent: Record<string, unknown> = {}
      for (const [k, v] of Object.entries(current.sentFields)) {
        if (!event.fields.has(k)) nextSent[k] = v
      }
      const seq = hasKeys(nextSent) ? current.seq : current.inFlightCount > 0 ? current.seq : -1
      return { ...current, sentFields: nextSent, seq }
    }
    case "user_clear_write":
      return {
        ...current,
        fieldDrafts: {},
        sentFields: {},
        seq: current.inFlightCount > 0 ? current.seq : -1,
      }
    case "server_ack": {
      if (event.op === "write") {
        const remaining = Math.max(0, current.inFlightCount - 1)
        const ownEtags = event.etag ? addToSet(current.ownEtags, event.etag) : current.ownEtags
        const lastOwnEtag = event.etag ?? current.lastOwnEtag
        const seq = remaining > 0 ? NOT_YET : event.ackSeq
        return { ...current, inFlightCount: remaining, ownEtags, lastOwnEtag, seq }
      }
      if (event.op === "patch") {
        const patches =
          event.patchId === undefined
            ? current.patches
            : current.patches.map((p) => (p.id === event.patchId ? { ...p, seq: event.ackSeq } : p))
        const ownEtags = event.etag ? addToSet(current.ownEtags, event.etag) : current.ownEtags
        const lastOwnEtag = event.etag ?? current.lastOwnEtag
        return { ...current, patches, ownEtags, lastOwnEtag }
      }
      return current
    }
    case "server_error": {
      if (event.op === "write") {
        const restored: Record<string, unknown> = {}
        const nextSent: Record<string, unknown> = { ...current.sentFields }
        for (const [field, value] of Object.entries(event.failedFields ?? {})) {
          if (field in nextSent && same(nextSent[field], value)) {
            delete nextSent[field]
            if (!(field in current.fieldDrafts)) restored[field] = value
          }
        }
        const nextDrafts = hasKeys(restored) ? { ...restored, ...current.fieldDrafts } : current.fieldDrafts
        const remaining = Math.max(0, current.inFlightCount - 1)
        const seq = remaining > 0
          ? NOT_YET
          : hasKeys(nextSent)
            ? (current.seq === NOT_YET ? (event.fallbackSeq ?? -1) : current.seq)
            : -1
        return { ...current, fieldDrafts: nextDrafts, sentFields: nextSent, inFlightCount: remaining, seq }
      }
      if (event.op === "patch") {
        const patches =
          event.patchId === undefined ? current.patches : current.patches.filter((p) => p.id !== event.patchId)
        return { ...current, patches }
      }
      return current
    }
  }
}

function reconcileWriteSnapshot(
  id: NodeId,
  w: PendingWriteState,
  event: Extract<OverlayEvent, { type: "server_snapshot" }>,
  forceMine = false,
): OverlayTransitionResult {
  if (!event.present || !event.asset) {
    return { overlay: { kind: "idle" }, effects: [{ type: "remove_node", id }], dropRecord: true }
  }
  const asset = event.asset
  const patches = w.patches.filter(
    (p) => p.seq >= event.snapshotSeq || (p.adds !== undefined && p.seq >= event.rowSeq && !asset.prefixes?.some((held) => held.number === p.adds)),
  )
  const maxPatchSeq = w.patches.reduce((max, p) => Math.max(max, p.seq), -1)
  const effectiveSeq = Math.max(w.seq, maxPatchSeq)
  const stale = effectiveSeq >= 0 && event.snapshotSeq <= effectiveSeq
  const between = Boolean(asset.etag && asset.etag !== w.lastOwnEtag && w.ownEtags.has(asset.etag))
  const mine =
    forceMine ||
    w.inFlightCount > 0 ||
    Boolean(asset.etag && (asset.etag === w.lastOwnEtag || w.ownEtags.has(asset.etag)))

  const settledOwnEtags =
    !stale && !between && patches.length === 0 && w.inFlightCount === 0 && !hasKeys(w.sentFields)
  const shouldClearSent = !stale && !between && (asset.etag !== event.prevAssetEtag || w.seq >= 0 || settledOwnEtags)
  const nextWrite: PendingWriteState = shouldClearSent
    ? {
        ...w,
        patches,
        sentFields: w.inFlightCount > 0 ? w.sentFields : {},
        seq: w.inFlightCount > 0 ? w.seq : -1,
        ownEtags: w.inFlightCount > 0 ? w.ownEtags : EMPTY_SET,
        lastOwnEtag: w.inFlightCount > 0 ? w.lastOwnEtag : null,
      }
    : { ...w, patches }

  const runTypedOver = shouldClearSent && w.inFlightCount === 0
  return {
    overlay: overlayFromWrite(nextWrite),
    effects: [{ type: "reconcile_asset", id, asset, mine, runTypedOver }],
  }
}

/**
 * Exhaustive pure 5-state `NodeOverlay` transition reducer.
 * Handles every `(NodeOverlay × OverlayEvent)` cell with zero side effects or wall-clock timers.
 */
export function transitionOverlay(id: NodeId, overlay: NodeOverlay, event: OverlayEvent): OverlayTransitionResult {
  if (event.type === "user_create") {
    return {
      overlay: {
        kind: "creating",
        tempId: event.tempId,
        stage: event.placing ? "placing" : "submitting",
        seq: NOT_YET,
        initialAsset: event.initialAsset,
        landedFile: event.landedFile,
        placing: event.placing,
      },
      effects: [],
    }
  }

  switch (overlay.kind) {
    case "idle": {
      switch (event.type) {
        case "user_rename":
          return {
            overlay: {
              kind: "renaming",
              fromServerName: event.currentServerName ?? event.fromName,
              intermediateNames: EMPTY_SET,
              draftName: event.toName,
              baseRev: event.baseRev,
              stage: "in_flight",
              inFlightCount: 1,
              seq: NOT_YET,
            },
            effects: [],
          }
        case "user_draft":
        case "user_discard_draft":
        case "user_write":
        case "user_overlay_patch":
        case "user_prune_fields":
        case "user_clear_write":
          return { overlay: overlayFromWrite(applyWriteMutation(EMPTY_WRITE, event)), effects: [] }
        case "user_delete":
          return {
            overlay: {
              kind: "deleting",
              serverName: event.serverName,
              snapshot: event.snapshot,
              startedSeq: event.startedSeq,
              ackSeq: null,
              sawConcurrentRecreate: false,
              baseRev: event.baseRev,
            },
            effects: [],
          }
        case "user_undo_restore":
          return {
            overlay: {
              kind: "creating",
              tempId: event.tempId,
              stage: "submitting",
              seq: NOT_YET,
              initialAsset: event.snapshot.record.serverAsset ?? event.snapshot.record.asset,
            },
            effects: [{ type: "restore_node", snapshot: event.snapshot }],
          }
        case "server_ack":
        case "server_error":
          return { overlay, effects: [] }
        case "server_snapshot":
          if (!event.present || !event.asset) {
            return { overlay, effects: [{ type: "remove_node", id }], dropRecord: true }
          }
          return {
            overlay,
            effects: [{ type: "reconcile_asset", id, asset: event.asset, mine: false, runTypedOver: true }],
          }
      }
      return assertNever(event)
    }

    case "creating": {
      switch (event.type) {
        case "user_rename": {
          if (overlay.stage === "acked") {
            return {
              overlay: {
                kind: "renaming",
                fromServerName: event.currentServerName ?? event.fromName,
                intermediateNames: EMPTY_SET,
                draftName: event.toName,
                baseRev: event.baseRev,
                stage: "in_flight",
                inFlightCount: 1,
                seq: NOT_YET,
                pendingWrite: toPendingWrite(overlay),
              },
              effects: [],
            }
          }
          // Renamed while create is still submitting/placing: track pending rename intent so create ack transitions cleanly to `renaming`.
          const prev = overlay.pendingRename
          const intermediates =
            prev && prev.draftName !== event.toName
              ? addToSet(prev.intermediateNames, prev.draftName)
              : (prev?.intermediateNames ?? EMPTY_SET)
          return {
            overlay: {
              ...overlay,
              pendingRename: {
                draftName: event.toName,
                inFlightCount: (prev?.inFlightCount ?? 0) + 1,
                intermediateNames: intermediates,
              },
            },
            effects: [],
          }
        }
        case "user_draft":
        case "user_discard_draft":
        case "user_write":
        case "user_overlay_patch":
        case "user_prune_fields":
        case "user_clear_write": {
          const nextPending = applyWriteMutation(toPendingWrite(overlay) ?? EMPTY_WRITE, event)
          return {
            overlay: { ...overlay, pendingWrite: isWriteStateEmpty(nextPending) ? undefined : nextPending },
            effects: [],
          }
        }
        case "user_delete":
          if (overlay.stage === "placing") {
            return { overlay: { kind: "idle" }, effects: [{ type: "remove_node", id }], dropRecord: true }
          }
          return {
            overlay: {
              kind: "deleting",
              serverName: event.serverName,
              snapshot: event.snapshot,
              startedSeq: event.startedSeq,
              ackSeq: null,
              sawConcurrentRecreate: false,
              baseRev: event.baseRev,
            },
            effects: [],
          }
        case "user_undo_restore":
          return { overlay, effects: [] }
        case "server_ack": {
          if (event.op === "create") {
            const effects: OverlayEffect[] = event.serverName
              ? [{ type: "commit_server_name", id, serverName: event.serverName }]
              : []
            if (overlay.pendingRename) {
              const pr = overlay.pendingRename
              const fromServerName = event.serverName ?? pr.draftName
              return {
                overlay: {
                  kind: "renaming",
                  fromServerName,
                  intermediateNames: pr.intermediateNames,
                  draftName: pr.draftName,
                  baseRev: event.etag ?? overlay.ackEtag ?? null,
                  stage: pr.inFlightCount > 0 ? "in_flight" : "acked",
                  inFlightCount: pr.inFlightCount,
                  seq: pr.inFlightCount > 0 ? NOT_YET : event.ackSeq,
                  priorAckSeq: event.ackSeq,
                  pendingWrite: toPendingWrite(overlay),
                },
                effects,
              }
            }
            return {
              overlay: {
                ...overlay,
                stage: "acked",
                seq: event.ackSeq,
                ackEtag: event.etag ?? overlay.ackEtag,
                landedFile: event.landedFile ?? overlay.landedFile,
                placing: undefined,
              },
              effects,
            }
          }
          if (event.op === "rename" && overlay.pendingRename) {
            const remaining = Math.max(0, overlay.pendingRename.inFlightCount - 1)
            const effects: OverlayEffect[] = event.serverName
              ? [{ type: "commit_server_name", id, serverName: event.serverName }]
              : []
            return {
              overlay: {
                ...overlay,
                pendingRename: { ...overlay.pendingRename, inFlightCount: remaining },
              },
              effects,
            }
          }
          if (event.op === "write" || event.op === "patch") {
            const nextPending = applyWriteMutation(toPendingWrite(overlay) ?? EMPTY_WRITE, event)
            return {
              overlay: { ...overlay, pendingWrite: isWriteStateEmpty(nextPending) ? undefined : nextPending },
              effects: [],
            }
          }
          return { overlay, effects: [] }
        }
        case "server_snapshot": {
          // Placing, submitting, or stale read begun at/before create ack: keep creating record intact.
          if (overlay.stage !== "acked" || event.snapshotSeq <= overlay.seq) {
            return { overlay, effects: [] }
          }
          if (!event.present || !event.asset) {
            if (overlay.landedFile && event.wholeSnapshotSeq <= overlay.seq) return { overlay, effects: [] }
            return { overlay: { kind: "idle" }, effects: [{ type: "remove_node", id }], dropRecord: true }
          }
          const carried = toPendingWrite(overlay)
          if (carried) {
            return reconcileWriteSnapshot(id, carried, event, true)
          }
          return {
            overlay: { kind: "idle" },
            effects: [{ type: "reconcile_asset", id, asset: event.asset, mine: true, runTypedOver: false }],
          }
        }
        case "server_error": {
          if (event.op === "create") {
            const effects: OverlayEffect[] = [{ type: "remove_node", id }]
            if (event.message) effects.push({ type: "notify_error", message: event.message, error: event.error })
            return { overlay: { kind: "idle" }, effects, dropRecord: true }
          }
          if (event.op === "rename" && overlay.pendingRename) {
            const remaining = Math.max(0, overlay.pendingRename.inFlightCount - 1)
            const effects: OverlayEffect[] = []
            if (event.message) effects.push({ type: "notify_error", message: event.message, error: event.error })
            if (remaining > 0) {
              return {
                overlay: {
                  ...overlay,
                  pendingRename: { ...overlay.pendingRename, inFlightCount: remaining },
                },
                effects,
              }
            }
            if (event.revertedToServerName) {
              effects.unshift({ type: "revert_local_name", id, toName: event.revertedToServerName })
            }
            return {
              overlay: { ...overlay, pendingRename: undefined },
              effects,
            }
          }
          if (event.op === "write" || event.op === "patch") {
            const nextPending = applyWriteMutation(toPendingWrite(overlay) ?? EMPTY_WRITE, event)
            const effects: OverlayEffect[] = event.message
              ? [{ type: "notify_error", message: event.message, error: event.error }]
              : []
            return {
              overlay: { ...overlay, pendingWrite: isWriteStateEmpty(nextPending) ? undefined : nextPending },
              effects,
            }
          }
          return { overlay, effects: [] }
        }
      }
      return assertNever(event)
    }

    case "renaming": {
      switch (event.type) {
        case "user_rename": {
          const intermediates =
            overlay.draftName !== overlay.fromServerName
              ? addToSet(overlay.intermediateNames, overlay.draftName)
              : overlay.intermediateNames
          return {
            overlay: {
              ...overlay,
              intermediateNames: intermediates,
              draftName: event.toName,
              stage: "in_flight",
              inFlightCount: overlay.inFlightCount + 1,
              seq: NOT_YET,
              priorAckSeq: overlay.stage === "acked" ? overlay.seq : overlay.priorAckSeq,
            },
            effects: [],
          }
        }
        case "user_draft":
        case "user_discard_draft":
        case "user_write":
        case "user_overlay_patch":
        case "user_prune_fields":
        case "user_clear_write": {
          const nextPending = applyWriteMutation(overlay.pendingWrite ?? EMPTY_WRITE, event)
          return {
            overlay: { ...overlay, pendingWrite: isWriteStateEmpty(nextPending) ? undefined : nextPending },
            effects: [],
          }
        }
        case "user_delete":
          return {
            overlay: {
              kind: "deleting",
              serverName: event.serverName,
              snapshot: event.snapshot,
              startedSeq: event.startedSeq,
              ackSeq: null,
              sawConcurrentRecreate: false,
              baseRev: event.baseRev,
            },
            effects: [],
          }
        case "user_undo_restore":
          return { overlay, effects: [] }
        case "server_ack": {
          if (event.op === "rename") {
            const remaining = Math.max(0, overlay.inFlightCount - 1)
            const serverName = event.serverName ?? overlay.draftName
            const intermediates =
              serverName !== overlay.fromServerName && serverName !== overlay.draftName
                ? addToSet(overlay.intermediateNames, serverName)
                : overlay.intermediateNames
            return {
              overlay: {
                ...overlay,
                intermediateNames: intermediates,
                stage: remaining === 0 ? "acked" : "in_flight",
                inFlightCount: remaining,
                seq: remaining === 0 ? event.ackSeq : NOT_YET,
                priorAckSeq: event.ackSeq,
              },
              effects: [{ type: "commit_server_name", id, serverName }],
            }
          }
          if (event.op === "write" || event.op === "patch") {
            const nextPending = applyWriteMutation(overlay.pendingWrite ?? EMPTY_WRITE, event)
            return {
              overlay: { ...overlay, pendingWrite: isWriteStateEmpty(nextPending) ? undefined : nextPending },
              effects: [],
            }
          }
          return { overlay, effects: [] }
        }
        case "server_snapshot": {
          // Round-trip rename (e.g. C -> D -> C) still in flight where server currently reports C:
          // reconcile incoming asset updates without dropping or duplicating the node.
          if (
            overlay.stage === "in_flight" &&
            overlay.draftName === overlay.fromServerName &&
            event.present &&
            event.asset &&
            event.asset.name === overlay.draftName
          ) {
            if (overlay.pendingWrite) {
              const sub = reconcileWriteSnapshot(id, overlay.pendingWrite, event)
              return {
                overlay: {
                  ...overlay,
                  pendingWrite: sub.overlay.kind === "writing" ? toPendingWrite(sub.overlay) : undefined,
                },
                effects: sub.effects,
              }
            }
            return {
              overlay,
              effects: [{ type: "reconcile_asset", id, asset: event.asset, mine: false, runTypedOver: true }],
            }
          }

          if (overlay.stage !== "acked") {
            return { overlay, effects: [] }
          }

          const settled =
            event.wholeSnapshotSeq > overlay.seq ||
            (event.present &&
              event.asset?.name === overlay.draftName &&
              (!event.oldNamePresent || (event.snapshotSeq > overlay.seq && Boolean(event.oldNameReusedByOther))))

          if (!settled) {
            // Never drop box on partial offline read omitting renamed box (e2e 44082601717).
            return { overlay, effects: [] }
          }

          if (!event.present || !event.asset) {
            return { overlay: { kind: "idle" }, effects: [{ type: "remove_node", id }], dropRecord: true }
          }
          if (overlay.pendingWrite) {
            return reconcileWriteSnapshot(id, overlay.pendingWrite, event)
          }
          return {
            overlay: { kind: "idle" },
            effects: [{ type: "reconcile_asset", id, asset: event.asset, mine: false, runTypedOver: true }],
          }
        }
        case "server_error": {
          if (event.op === "rename") {
            const remaining = Math.max(0, overlay.inFlightCount - 1)
            const effects: OverlayEffect[] = []
            if (event.message) effects.push({ type: "notify_error", message: event.message, error: event.error })

            // If a newer rename is still in flight behind this failed one (e.g. A->B failed while B->C is queued),
            // preserve `draftName` / localName so the queued rename executes cleanly against the server name.
            if (remaining > 0) {
              return {
                overlay: {
                  ...overlay,
                  stage: "in_flight",
                  inFlightCount: remaining,
                  seq: NOT_YET,
                },
                effects,
              }
            }

            const revertTo = event.revertedToServerName ?? overlay.fromServerName
            effects.unshift({ type: "revert_local_name", id, toName: revertTo })

            if (revertTo === overlay.fromServerName) {
              const nextOverlay = overlay.pendingWrite ? overlayFromWrite(overlay.pendingWrite) : ({ kind: "idle" } as const)
              return { overlay: nextOverlay, effects }
            }
            // Chained rename refusal (e.g. A->B acked, B->C refused): keep `fromServerName=A, draftName=B`
            // with restored `priorAckSeq` so the next partial read retires cleanly.
            return {
              overlay: {
                ...overlay,
                draftName: revertTo,
                stage: "acked",
                inFlightCount: 0,
                seq: overlay.priorAckSeq ?? event.fallbackSeq ?? 0,
              },
              effects,
            }
          }
          if (event.op === "write" || event.op === "patch") {
            const nextPending = applyWriteMutation(overlay.pendingWrite ?? EMPTY_WRITE, event)
            const effects: OverlayEffect[] = event.message
              ? [{ type: "notify_error", message: event.message, error: event.error }]
              : []
            return {
              overlay: { ...overlay, pendingWrite: isWriteStateEmpty(nextPending) ? undefined : nextPending },
              effects,
            }
          }
          return { overlay, effects: [] }
        }
      }
      return assertNever(event)
    }

    case "writing": {
      switch (event.type) {
        case "user_rename":
          return {
            overlay: {
              kind: "renaming",
              fromServerName: event.currentServerName ?? event.fromName,
              intermediateNames: EMPTY_SET,
              draftName: event.toName,
              baseRev: event.baseRev,
              stage: "in_flight",
              inFlightCount: 1,
              seq: NOT_YET,
              pendingWrite: toPendingWrite(overlay),
            },
            effects: [],
          }
        case "user_draft":
        case "user_discard_draft":
        case "user_write":
        case "user_overlay_patch":
        case "user_prune_fields":
        case "user_clear_write":
          return { overlay: overlayFromWrite(applyWriteMutation(overlay, event)), effects: [] }
        case "user_delete":
          return {
            overlay: {
              kind: "deleting",
              serverName: event.serverName,
              snapshot: event.snapshot,
              startedSeq: event.startedSeq,
              ackSeq: null,
              sawConcurrentRecreate: false,
              baseRev: event.baseRev,
            },
            effects: [],
          }
        case "user_undo_restore":
          return { overlay, effects: [] }
        case "server_ack":
          return { overlay: overlayFromWrite(applyWriteMutation(overlay, event)), effects: [] }
        case "server_snapshot":
          return reconcileWriteSnapshot(id, overlay, event)
        case "server_error": {
          const nextOverlay = overlayFromWrite(applyWriteMutation(overlay, event))
          const effects: OverlayEffect[] = event.message
            ? [{ type: "notify_error", message: event.message, error: event.error }]
            : []
          return { overlay: nextOverlay, effects }
        }
      }
      return assertNever(event)
    }

    case "deleting": {
      switch (event.type) {
        case "user_undo_restore":
          return {
            overlay: {
              kind: "creating",
              tempId: event.tempId,
              stage: "submitting",
              seq: NOT_YET,
              initialAsset: event.snapshot.record.serverAsset ?? event.snapshot.record.asset,
            },
            effects: [{ type: "restore_node", snapshot: event.snapshot }],
          }
        case "user_rename":
        case "user_draft":
        case "user_discard_draft":
        case "user_write":
        case "user_overlay_patch":
        case "user_prune_fields":
        case "user_clear_write":
        case "user_delete":
          return { overlay, effects: [] }
        case "server_ack": {
          if (event.op === "rename" && event.serverName) {
            return {
              overlay: { ...overlay, serverName: event.serverName },
              effects: [{ type: "commit_server_name", id, serverName: event.serverName }],
            }
          }
          if (event.op !== "delete") return { overlay, effects: [] }
          // e2e 43722005881: concurrent recreate seen before DELETE ack -> force read_whole_project.
          const effects: OverlayEffect[] = overlay.sawConcurrentRecreate ? [{ type: "read_whole_project" }] : []
          return {
            overlay: { ...overlay, ackSeq: event.ackSeq, sawConcurrentRecreate: false },
            effects,
          }
        }
        case "server_snapshot": {
          if (!event.present || (overlay.ackSeq !== null && event.snapshotSeq > overlay.ackSeq)) {
            // Tombstone settled: drop it (if `present`, reconcileSnapshot will spawn a fresh idle record).
            return { overlay: { kind: "idle" }, effects: [], dropRecord: true }
          }
          if (event.present && event.snapshotSeq > overlay.startedSeq) {
            if (overlay.ackSeq === null) {
              return { overlay: { ...overlay, sawConcurrentRecreate: true }, effects: [] }
            }
            return { overlay, effects: [{ type: "read_whole_project" }] }
          }
          return { overlay, effects: [] }
        }
        case "server_error": {
          if (event.op !== "delete") return { overlay, effects: [] }
          const effects: OverlayEffect[] = [{ type: "restore_node", snapshot: overlay.snapshot }]
          if (event.message) effects.push({ type: "notify_error", message: event.message, error: event.error })
          return { overlay: { kind: "idle" }, effects, dropRecord: true }
        }
      }
      return assertNever(event)
    }
  }
  return assertNever(overlay)
}

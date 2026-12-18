import type { Asset, Card, NoGpu, NoRoom, Standing } from "../../api/calcifer"
import type { Entity } from "../../types"
import { transitionOverlay, type OverlayEffect } from "./nodeOverlay"
import {
  QUIET_RENDER,
  deriveEffectiveAsset,
  deriveEffectiveEntity,
  type MutationSeq,
  type NodeId,
  type NodeRecord,
} from "./types"

export interface ProjectSnapshot {
  readonly assets: ReadonlyArray<Asset>
  readonly entities: ReadonlyArray<Entity>
  readonly assetsByName: ReadonlyMap<string, Asset>
  readonly entitiesByName: ReadonlyMap<string, Entity>
  readonly presentNames: ReadonlySet<string>
  readonly queued: ReadonlySet<string>
  readonly noRoom: ReadonlyMap<string, NoRoom>
  readonly noGpu: ReadonlyMap<string, NoGpu>
  readonly warnings: ReadonlyMap<string, string[]>
  readonly entityLinked: ReadonlyMap<string, Standing | "failed">
  readonly began: MutationSeq
  readonly wholeBegan: MutationSeq
}

export interface ReconcileResult {
  readonly nextRecords: Map<NodeId, NodeRecord>
  readonly effects: OverlayEffect[]
  readonly freshAssets: Asset[]
  readonly freshEntities: Entity[]
  readonly activeRunOwners: Map<number, NodeId>
}

function hasActiveLocalNode(
  records: ReadonlyMap<NodeId, NodeRecord>,
  name: string,
  excludingId: NodeId,
  snapshotSeq: MutationSeq,
): boolean {
  for (const [id, rec] of records) {
    if (id === excludingId || rec.overlay.kind === "deleting") continue
    if (rec.localName !== name) continue
    // A newly created node reusing `name` is settled once its creation is acked before `snapshotSeq`.
    if (rec.overlay.kind === "creating" && (rec.overlay.stage !== "acked" || rec.overlay.seq >= snapshotSeq)) {
      return false
    }
    return true
  }
  return false
}

/** Whether another settled active (non-deleting) record already owns `name` on the server as of `snapshotSeq`. */
function isOwnedByOtherActive(
  records: ReadonlyMap<NodeId, NodeRecord> | undefined,
  name: string,
  excludingId: NodeId,
  snapshotSeq: MutationSeq,
): boolean {
  if (!records) return false
  for (const [id, rec] of records) {
    if (id === excludingId || rec.overlay.kind === "deleting") continue
    // A newly created node not yet acked before `snapshotSeq` cannot own the server's pre-existing `name` entry.
    if (rec.overlay.kind === "creating" && (rec.overlay.stage !== "acked" || rec.overlay.seq >= snapshotSeq)) {
      continue
    }
    if (rec.localName === name || rec.serverName === name) return true
    if (rec.overlay.kind === "renaming" && rec.overlay.draftName === name) return true
    if (rec.overlay.kind === "creating" && rec.overlay.pendingRename?.draftName === name) return true
  }
  return false
}

/** Resolves which server name in `snapshot` belongs to `record` (pure, zero side effects). */
export function serverLookupName(
  record: NodeRecord,
  snapshot: ProjectSnapshot,
  records?: ReadonlyMap<NodeId, NodeRecord>,
): string | null {
  switch (record.overlay.kind) {
    case "deleting":
      return record.overlay.serverName
    case "creating":
      return record.overlay.stage === "acked" ? (record.serverName ?? record.localName) : null
    case "renaming": {
      if (snapshot.presentNames.has(record.overlay.draftName)) return record.overlay.draftName
      // Once acked and superseded by a strictly newer whole snapshot, never fall back to old/intermediate names.
      if (record.overlay.stage === "acked" && snapshot.wholeBegan > record.overlay.seq) {
        return record.overlay.draftName
      }
      if (
        record.serverName &&
        record.serverName !== record.overlay.draftName &&
        snapshot.presentNames.has(record.serverName) &&
        !isOwnedByOtherActive(records, record.serverName, record.id, snapshot.began)
      ) {
        return record.serverName
      }
      if (
        snapshot.presentNames.has(record.overlay.fromServerName) &&
        !isOwnedByOtherActive(records, record.overlay.fromServerName, record.id, snapshot.began)
      ) {
        return record.overlay.fromServerName
      }
      for (const mid of record.overlay.intermediateNames) {
        if (snapshot.presentNames.has(mid) && !isOwnedByOtherActive(records, mid, record.id, snapshot.began)) {
          return mid
        }
      }
      return record.overlay.draftName
    }
    case "idle":
    case "writing":
      return record.serverName ?? record.localName
  }
}

/** Whether `serverName` is claimed/hidden by an active overlay so a duplicate fresh node must not spawn. */
function isClaimedByOverlay(records: ReadonlyMap<NodeId, NodeRecord>, serverName: string): boolean {
  for (const rec of records.values()) {
    const o = rec.overlay
    if (o.kind === "deleting" && o.serverName === serverName) return true
    if (
      o.kind === "renaming" &&
      (o.fromServerName === serverName || o.draftName === serverName || o.intermediateNames.has(serverName))
    ) {
      return true
    }
    if (
      o.kind === "creating" &&
      (rec.localName === serverName ||
        rec.serverName === serverName ||
        o.pendingRename?.draftName === serverName ||
        o.pendingRename?.intermediateNames.has(serverName))
    ) {
      return true
    }
  }
  return false
}

function sameStringList(a?: readonly string[], b?: readonly string[]): boolean {
  if (a === b) return true
  if (!a || !b || a.length !== b.length) return false
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false
  return true
}

export function createIdleRecord(id: NodeId, asset: Asset, card: Card): NodeRecord {
  return {
    id,
    localName: asset.name,
    serverName: asset.name,
    serverAsset: asset,
    serverCard: card,
    asset,
    overlay: { kind: "idle" },
    pose: { kind: "synced", card },
    render: QUIET_RENDER,
    ui: {},
  }
}

/**
 * Pure snapshot reconciliation over `Map<NodeId, NodeRecord>`.
 * Runs every tracked node through ONE exhaustive `transitionOverlay()` switch and collects genuinely fresh server elements.
 */
export function reconcileSnapshot(
  records: ReadonlyMap<NodeId, NodeRecord>,
  snapshot: ProjectSnapshot,
  opts: { hasSubmittingImport?: boolean } = {},
): ReconcileResult {
  const effects: OverlayEffect[] = []
  const nextRecords = new Map<NodeId, NodeRecord>()
  const matchedServerNames = new Set<string>()
  const activeRunOwners = new Map<number, NodeId>()

  // 1. Reconcile every tracked NodeRecord through ONE exhaustive transitionOverlay() switch.
  for (const [id, record] of records) {
    // Entity records follow simple presence/update reconciliation.
    if (record.serverEntity || record.entity) {
      const lookup = record.serverName ?? record.localName
      const entity = snapshot.entitiesByName.get(lookup)
      if (entity) {
        matchedServerNames.add(entity.name)
        const linked = snapshot.entityLinked.get(entity.name)
        const warnings = snapshot.warnings.get(entity.name)
        const nextEntity =
          record.serverEntity === entity && record.serverName === entity.name
            ? record.entity
            : deriveEffectiveEntity(entity, record.localName)
        const sameUi = record.ui.linked === linked && sameStringList(record.ui.warnings, warnings)
        if (
          record.serverName === entity.name &&
          record.serverEntity === entity &&
          record.entity === nextEntity &&
          sameUi
        ) {
          nextRecords.set(id, record)
        } else {
          nextRecords.set(id, {
            ...record,
            serverName: entity.name,
            serverEntity: entity,
            entity: nextEntity,
            ui: sameUi ? record.ui : { ...record.ui, linked, warnings },
          })
        }
      } else if (record.overlay.kind === "idle") {
        effects.push({ type: "remove_node", id })
      } else {
        nextRecords.set(id, record)
      }
      continue
    }

    const lookupName = serverLookupName(record, snapshot, records)
    const incoming = lookupName ? snapshot.assetsByName.get(lookupName) : undefined
    if (lookupName && incoming && record.overlay.kind !== "deleting") {
      // Only claim the server name as matched when it actually belongs to this node (not a stale name reused by another).
      if (record.overlay.kind !== "creating" || record.overlay.stage === "acked") {
        matchedServerNames.add(lookupName)
      }
    }

    const result = transitionOverlay(id, record.overlay, {
      type: "server_snapshot",
      present: Boolean(incoming),
      asset: incoming,
      prevAssetEtag: record.serverAsset?.etag ?? null,
      snapshotSeq: snapshot.began,
      wholeSnapshotSeq: snapshot.wholeBegan,
      oldNamePresent: record.overlay.kind === "renaming" && snapshot.presentNames.has(record.overlay.fromServerName),
      oldNameReusedByOther:
        record.overlay.kind === "renaming" &&
        hasActiveLocalNode(records, record.overlay.fromServerName, id, snapshot.began),
    })

    effects.push(...result.effects)

    if (incoming && record.overlay.kind !== "deleting") {
      const staleCreating =
        record.overlay.kind === "creating" &&
        (record.overlay.stage !== "acked" || snapshot.began <= record.overlay.seq)
      if (!staleCreating) {
        for (const num of incoming.making ?? []) activeRunOwners.set(num, id)
      }
    }

    if (result.dropRecord) continue

    const updatedServerAsset =
      result.effects.some((e) => e.type === "reconcile_asset") && incoming ? incoming : record.serverAsset
    const nextAsset =
      updatedServerAsset === record.serverAsset && result.overlay === record.overlay
        ? record.asset
        : deriveEffectiveAsset(updatedServerAsset, result.overlay, record.localName)
    if (
      updatedServerAsset === record.serverAsset &&
      nextAsset === record.asset &&
      result.overlay === record.overlay
    ) {
      nextRecords.set(id, record)
    } else {
      const nextRecord: NodeRecord = {
        ...record,
        serverAsset: updatedServerAsset,
        asset: nextAsset,
        overlay: result.overlay,
      }
      nextRecords.set(id, nextRecord)
    }
  }

  // 2. Collect genuinely fresh server assets/entities not claimed by any active record or overlay.
  const freshAssets: Asset[] = []
  const freshEntities: Entity[] = []
  if (!opts.hasSubmittingImport) {
    for (const asset of snapshot.assets) {
      if (matchedServerNames.has(asset.name) || isClaimedByOverlay(nextRecords, asset.name)) continue
      freshAssets.push(asset)
    }
    for (const entity of snapshot.entities) {
      if (matchedServerNames.has(entity.name) || isClaimedByOverlay(nextRecords, entity.name)) continue
      freshEntities.push(entity)
    }
  }

  return { nextRecords, effects, freshAssets, freshEntities, activeRunOwners }
}

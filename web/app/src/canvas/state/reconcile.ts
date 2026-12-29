import type { Asks, Asset, NoMachine, NoRoom, Standing } from "../../api/calcifer"
import type { Entity } from "../../types"
import { transitionOverlay, type OverlayEffect } from "./nodeOverlay"
import {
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
  readonly noMachine: ReadonlyMap<string, NoMachine>
  readonly asks: ReadonlyMap<string, Asks>
  readonly rewriting: ReadonlySet<string>
  readonly fetching: ReadonlyMap<string, string>
  readonly warnings: ReadonlyMap<string, string[]>
  readonly entityLinked: ReadonlyMap<string, Standing | "failed">
  /** The project's revision that what's here of a name is from: a box, or that there's none by it. */
  readonly seqAt: (name: string) => MutationSeq
  /** The heads a box's row was read at. */
  readonly headsOf: (name: string) => string[]
}

export interface ReconcileResult {
  readonly nextRecords: Map<NodeId, NodeRecord>
  readonly effects: OverlayEffect[]
  readonly freshAssets: Asset[]
  readonly freshEntities: Entity[]
  readonly activeRunOwners: Map<number, NodeId>
}

/** Whether another settled active (non-deleting) record already owns `name` on the server. */
function isOwnedByOtherActive(
  records: ReadonlyMap<NodeId, NodeRecord> | undefined,
  name: string,
  excludingId: NodeId,
  seqAt: ProjectSnapshot["seqAt"],
): boolean {
  if (!records) return false
  for (const [id, rec] of records) {
    if (id === excludingId || rec.overlay.kind === "deleting") continue
    // One made since can't own what stood by this name before.
    if (rec.overlay.kind === "creating" && (rec.overlay.stage !== "acked" || rec.overlay.seq > seqAt(name))) {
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
      // Acked, and none by its new name since: it's gone, whatever is called as it was before.
      if (record.overlay.stage === "acked" && snapshot.seqAt(record.overlay.draftName) >= record.overlay.seq) {
        return record.overlay.draftName
      }
      if (
        record.serverName &&
        record.serverName !== record.overlay.draftName &&
        snapshot.presentNames.has(record.serverName) &&
        !isOwnedByOtherActive(records, record.serverName, record.id, snapshot.seqAt)
      ) {
        return record.serverName
      }
      if (
        snapshot.presentNames.has(record.overlay.fromServerName) &&
        !isOwnedByOtherActive(records, record.overlay.fromServerName, record.id, snapshot.seqAt)
      ) {
        return record.overlay.fromServerName
      }
      for (const mid of record.overlay.intermediateNames) {
        if (snapshot.presentNames.has(mid) && !isOwnedByOtherActive(records, mid, record.id, snapshot.seqAt)) {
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
/**
 * Pure snapshot reconciliation over `Map<NodeId, NodeRecord>`.
 * Runs every tracked node through ONE exhaustive `transitionOverlay()` switch and collects genuinely fresh server elements.
 */
export function reconcileSnapshot(
  records: ReadonlyMap<NodeId, NodeRecord>,
  snapshot: ProjectSnapshot,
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
      rowSeq: lookupName ? snapshot.seqAt(lookupName) : 0,
      ...(record.overlay.kind === "renaming" && {
        oldNamePresent: record.overlay.fromServerName !== lookupName && snapshot.presentNames.has(record.overlay.fromServerName),
        oldNameSeq: snapshot.seqAt(record.overlay.fromServerName),
      }),
    })

    effects.push(...result.effects)

    if (incoming && record.overlay.kind !== "deleting") {
      const staleCreating =
        record.overlay.kind === "creating" &&
        (record.overlay.stage !== "acked" || snapshot.seqAt(incoming.name) < record.overlay.seq)
      if (!staleCreating) {
        for (const num of incoming.making ?? []) activeRunOwners.set(num, id)
      }
    }

    if (result.dropRecord) continue

    const taken = incoming && result.effects.some((e) => e.type === "reconcile_asset") ? incoming : undefined
    const updatedServerAsset = taken ?? record.serverAsset
    // Also of a row that says the same: put back from an older copy, the project doesn't have those from before.
    const heads = taken ? snapshot.headsOf(taken.name) : record.serverHeads
    const serverHeads = sameStringList(heads, record.serverHeads) ? record.serverHeads : heads
    const nextAsset =
      updatedServerAsset === record.serverAsset && result.overlay === record.overlay
        ? record.asset
        : deriveEffectiveAsset(updatedServerAsset, result.overlay, record.localName)
    if (
      updatedServerAsset === record.serverAsset &&
      serverHeads === record.serverHeads &&
      nextAsset === record.asset &&
      result.overlay === record.overlay
    ) {
      nextRecords.set(id, record)
    } else {
      const nextRecord: NodeRecord = {
        ...record,
        serverAsset: updatedServerAsset,
        serverHeads,
        asset: nextAsset,
        overlay: result.overlay,
      }
      nextRecords.set(id, nextRecord)
    }
  }

  // 2. Collect genuinely fresh server assets/entities not claimed by any active record or overlay.
  const freshAssets: Asset[] = []
  const freshEntities: Entity[] = []
  for (const asset of snapshot.assets) {
    if (matchedServerNames.has(asset.name) || isClaimedByOverlay(nextRecords, asset.name)) continue
    freshAssets.push(asset)
  }
  for (const entity of snapshot.entities) {
    if (matchedServerNames.has(entity.name) || isClaimedByOverlay(nextRecords, entity.name)) continue
    freshEntities.push(entity)
  }

  return { nextRecords, effects, freshAssets, freshEntities, activeRunOwners }
}

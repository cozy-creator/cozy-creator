import assert from "node:assert/strict"
import test from "node:test"
import { loadTs } from "./_ts_loader.mjs"

const state = await loadTs("canvas/state/index.ts")
const {
  asNodeId,
  NOT_YET,
  EMPTY_SET,
  EMPTY_WRITE,
  QUIET_RENDER,
  transitionOverlay,
  reconcileSnapshot,
  serverLookupName,
  createIdleRecord,
  startDragPose,
  cancelDragPose,
  queueMovePose,
  markMoveInFlightPose,
  ackMovePose,
  failMovePose,
  clearAckedPoseMask,
  reconcilePoseFromCanvas,
  reconcilePoseFromRow,
  hasArrivingOutput,
  startRenderOverlay,
  ackRenderOverlay,
  cancelTakeOptimistic,
  revertCancelTakeOverlay,
  cancelRenderOptimistic,
  reconcileRenderFromRun,
  reconcileRenderFromSnapshot,
  deriveEffectiveAsset,
  glimpseOf,
  isRenderAsked,
  isRenderCanceling,
} = state

function makeAsset(name, overrides = {}) {
  return {
    name,
    standing: "current",
    kind: "image",
    noun: "version",
    tool: "flux-2/image",
    versions: 0,
    status: "",
    etag: `etag-${name}-1`,
    fields: { node_kind: "image" },
    chosen: [],
    ...overrides,
  }
}

function makeSnapshot(assets, opts = {}) {
  const entities = opts.entities ?? []
  const assetsByName = new Map(assets.map((a) => [a.name, a]))
  const entitiesByName = new Map(entities.map((e) => [e.name, e]))
  const presentNames = new Set([...assetsByName.keys(), ...entitiesByName.keys()])
  return {
    assets,
    entities,
    assetsByName,
    entitiesByName,
    presentNames,
    queued: new Set(opts.queued ?? []),
    noRoom: new Map(),
    noGpu: new Map(),
    warnings: new Map(),
    entityLinked: new Map(),
    began: opts.began ?? 10,
    wholeBegan: opts.wholeBegan ?? opts.began ?? 10,
  }
}

function makeGoneSnapshot(id, name, asset = makeAsset(name)) {
  const record = createIdleRecord(id, asset, { x: 10, y: 20, w: 240 })
  return { localName: name, serverName: name, record, detachedNotes: [] }
}

// ─── 1. Exhaustive 5 × 4 (NodeOverlay × EventCategory) Transition Matrix ────

test("5x4 NodeOverlay matrix: idle state × (UserAction, ServerAck, ServerSnapshot, ServerError)", () => {
  const id = asNodeId("n1")
  const idle = { kind: "idle" }

  // UserAction: rename, draft, write, overlay_patch, delete, undo_restore
  const r1 = transitionOverlay(id, idle, { type: "user_rename", fromName: "a", toName: "b", currentServerName: "a", baseRev: "e1" })
  assert.equal(r1.overlay.kind, "renaming")
  assert.equal(r1.overlay.fromServerName, "a")
  assert.equal(r1.overlay.draftName, "b")
  assert.equal(r1.overlay.stage, "in_flight")
  assert.equal(r1.overlay.seq, NOT_YET)

  const r2 = transitionOverlay(id, idle, { type: "user_draft", field: "instructions", value: "hi", baseRev: "e1" })
  assert.equal(r2.overlay.kind, "writing")
  assert.equal(r2.overlay.fieldDrafts.instructions, "hi")
  assert.equal(r2.overlay.inFlightCount, 0)

  const r3 = transitionOverlay(id, idle, { type: "user_write", fields: { instructions: "saved" }, baseRev: "e1" })
  assert.equal(r3.overlay.kind, "writing")
  assert.equal(r3.overlay.sentFields.instructions, "saved")
  assert.equal(r3.overlay.inFlightCount, 1)
  assert.equal(r3.overlay.seq, NOT_YET)

  const snap = makeGoneSnapshot(id, "a")
  const r4 = transitionOverlay(id, idle, { type: "user_delete", serverName: "a", snapshot: snap, startedSeq: 5, baseRev: "e1" })
  assert.equal(r4.overlay.kind, "deleting")
  assert.equal(r4.overlay.ackSeq, null)
  assert.equal(r4.overlay.startedSeq, 5)

  // ServerAck & ServerError: idempotent no-op
  const ack = transitionOverlay(id, idle, { type: "server_ack", op: "write", ackSeq: 12 })
  assert.deepEqual(ack, { overlay: idle, effects: [] })
  const err = transitionOverlay(id, idle, { type: "server_error", op: "write", error: new Error("x") })
  assert.deepEqual(err, { overlay: idle, effects: [] })

  // ServerSnapshot: present -> reconcile_asset; !present -> remove_node + dropRecord
  const asset = makeAsset("a")
  const sPresent = transitionOverlay(id, idle, { type: "server_snapshot", present: true, asset, snapshotSeq: 10, wholeSnapshotSeq: 10 })
  assert.equal(sPresent.overlay.kind, "idle")
  assert.equal(sPresent.effects.length, 1)
  assert.equal(sPresent.effects[0].type, "reconcile_asset")

  const sAbsent = transitionOverlay(id, idle, { type: "server_snapshot", present: false, snapshotSeq: 10, wholeSnapshotSeq: 10 })
  assert.equal(sAbsent.dropRecord, true)
  assert.deepEqual(sAbsent.effects, [{ type: "remove_node", id }])
})

test("5x4 NodeOverlay matrix: creating state × (UserAction, ServerAck, ServerSnapshot, ServerError)", () => {
  const id = asNodeId("n2")
  const initialAsset = makeAsset("box_a")
  const submitting = transitionOverlay(id, { kind: "idle" }, {
    type: "user_create",
    tempId: id,
    localName: "box_a",
    initialAsset,
  }).overlay
  assert.equal(submitting.kind, "creating")
  assert.equal(submitting.stage, "submitting")

  // UserAction while submitting: write attaches to pendingWrite; delete while placing aborts immediately
  const withDraft = transitionOverlay(id, submitting, { type: "user_draft", field: "instructions", value: "typed early", baseRev: null }).overlay
  assert.equal(withDraft.kind, "creating")
  assert.equal(withDraft.pendingWrite.fieldDrafts.instructions, "typed early")

  const placing = {
    kind: "creating",
    tempId: id,
    stage: "placing",
    seq: NOT_YET,
    placing: { media: "image", stage: "reading", stem: "photo", abort: new AbortController() },
  }
  const delPlacing = transitionOverlay(id, placing, {
    type: "user_delete",
    serverName: "photo",
    snapshot: makeGoneSnapshot(id, "photo"),
    startedSeq: 1,
    baseRev: null,
  })
  assert.equal(delPlacing.dropRecord, true)
  assert.deepEqual(delPlacing.effects, [{ type: "remove_node", id }])

  // ServerSnapshot while submitting: stale/ignored
  const snapEarly = transitionOverlay(id, withDraft, { type: "server_snapshot", present: false, snapshotSeq: 99, wholeSnapshotSeq: 99 })
  assert.equal(snapEarly.dropRecord, undefined)
  assert.equal(snapEarly.overlay.kind, "creating")

  // ServerAck(create): stage -> acked, seq = ackSeq, emits commit_server_name
  const acked = transitionOverlay(id, withDraft, { type: "server_ack", op: "create", ackSeq: 20, serverName: "box_a", etag: "etag-c1" })
  assert.equal(acked.overlay.kind, "creating")
  assert.equal(acked.overlay.stage, "acked")
  assert.equal(acked.overlay.seq, 20)
  assert.equal(acked.overlay.ackEtag, "etag-c1")
  assert.deepEqual(acked.effects, [{ type: "commit_server_name", id, serverName: "box_a" }])

  // ServerSnapshot(snapshotSeq <= seq): ignored
  const snapStale = transitionOverlay(id, acked.overlay, { type: "server_snapshot", present: false, snapshotSeq: 20, wholeSnapshotSeq: 20 })
  assert.equal(snapStale.dropRecord, undefined)
  assert.equal(snapStale.overlay.kind, "creating")

  // ServerSnapshot(present && snapshotSeq > seq): carries pendingWrite into writing (or idle if none)
  const snapFresh = transitionOverlay(id, acked.overlay, {
    type: "server_snapshot",
    present: true,
    asset: makeAsset("box_a", { etag: "etag-c1" }),
    snapshotSeq: 21,
    wholeSnapshotSeq: 21,
  })
  assert.equal(snapFresh.overlay.kind, "writing")
  assert.equal(snapFresh.overlay.fieldDrafts.instructions, "typed early")
  assert.equal(snapFresh.effects[0].type, "reconcile_asset")
  assert.equal(snapFresh.effects[0].mine, true)

  // ServerSnapshot(!present && snapshotSeq > seq): drops record
  const snapGone = transitionOverlay(id, acked.overlay, { type: "server_snapshot", present: false, snapshotSeq: 25, wholeSnapshotSeq: 25 })
  assert.equal(snapGone.dropRecord, true)

  // ServerError(create): remove_node + notify_error
  const err = transitionOverlay(id, submitting, { type: "server_error", op: "create", error: new Error("500"), message: "Couldn't create" })
  assert.equal(err.dropRecord, true)
  assert.equal(err.effects[0].type, "remove_node")
  assert.equal(err.effects[1].type, "notify_error")
})

test("5x4 NodeOverlay matrix: renaming state × (UserAction, ServerAck, ServerSnapshot, ServerError)", () => {
  const id = asNodeId("n3")
  const r1 = transitionOverlay(id, { kind: "idle" }, {
    type: "user_rename",
    fromName: "A",
    toName: "B",
    currentServerName: "A",
    baseRev: "e0",
  }).overlay

  // Chained UserAction: B -> C
  const r2 = transitionOverlay(id, r1, {
    type: "user_rename",
    fromName: "B",
    toName: "C",
    currentServerName: "A",
    baseRev: "e0",
  }).overlay
  assert.equal(r2.kind, "renaming")
  assert.equal(r2.fromServerName, "A")
  assert.equal(r2.draftName, "C")
  assert.equal(r2.inFlightCount, 2)
  assert.ok(r2.intermediateNames.has("B"))

  // UserAction write during rename: stored in pendingWrite
  const r2w = transitionOverlay(id, r2, { type: "user_draft", field: "instructions", value: "mid-rename", baseRev: "e0" }).overlay
  assert.equal(r2w.pendingWrite.fieldDrafts.instructions, "mid-rename")

  // First ServerAck (A -> B): still in_flight (inFlightCount=1), commits serverName B
  const ack1 = transitionOverlay(id, r2w, { type: "server_ack", op: "rename", ackSeq: 10, serverName: "B" })
  assert.equal(ack1.overlay.kind, "renaming")
  assert.equal(ack1.overlay.stage, "in_flight")
  assert.equal(ack1.overlay.inFlightCount, 1)
  assert.deepEqual(ack1.effects, [{ type: "commit_server_name", id, serverName: "B" }])

  // Second ServerAck (B -> C): stage -> acked, seq = 15
  const ack2 = transitionOverlay(id, ack1.overlay, { type: "server_ack", op: "rename", ackSeq: 15, serverName: "C" })
  assert.equal(ack2.overlay.kind, "renaming")
  assert.equal(ack2.overlay.stage, "acked")
  assert.equal(ack2.overlay.seq, 15)

  // ServerSnapshot settled (present with C, oldName A absent): transitions to writing (preserving pendingWrite!)
  const settled = transitionOverlay(id, ack2.overlay, {
    type: "server_snapshot",
    present: true,
    asset: makeAsset("C", { etag: "e1" }),
    snapshotSeq: 16,
    wholeSnapshotSeq: 10,
    oldNamePresent: false,
  })
  assert.equal(settled.overlay.kind, "writing")
  assert.equal(settled.overlay.fieldDrafts.instructions, "mid-rename")
  assert.equal(settled.effects[0].type, "reconcile_asset")

  // ServerError(rename) on single rename: reverts to fromServerName, transitions to idle
  const err = transitionOverlay(id, r1, {
    type: "server_error",
    op: "rename",
    error: new Error("conflict"),
    message: "Couldn't rename A",
    revertedToServerName: "A",
  })
  assert.equal(err.overlay.kind, "idle")
  assert.equal(err.effects[0].type, "revert_local_name")
  assert.equal(err.effects[0].toName, "A")
  assert.equal(err.effects[1].type, "notify_error")
})

test("5x4 NodeOverlay matrix: writing state × (UserAction, ServerAck, ServerSnapshot, ServerError)", () => {
  const id = asNodeId("n4")
  let overlay = { kind: "idle" }

  // UserAction: draft -> write -> overlay_patch -> rename preserves pendingWrite
  overlay = transitionOverlay(id, overlay, { type: "user_draft", field: "instructions", value: "hello", baseRev: "e0" }).overlay
  overlay = transitionOverlay(id, overlay, { type: "user_write", fields: { instructions: "hello" }, baseRev: "e0" }).overlay
  assert.equal(overlay.kind, "writing")
  assert.equal(overlay.inFlightCount, 1)
  assert.equal(overlay.seq, NOT_YET)
  assert.deepEqual(overlay.fieldDrafts, {})
  assert.equal(overlay.sentFields.instructions, "hello")

  // ServerAck(write): inFlightCount -> 0, seq -> 30, records ownEtag
  overlay = transitionOverlay(id, overlay, { type: "server_ack", op: "write", ackSeq: 30, etag: "e1" }).overlay
  assert.equal(overlay.kind, "writing")
  assert.equal(overlay.inFlightCount, 0)
  assert.equal(overlay.seq, 30)
  assert.ok(overlay.ownEtags.has("e1"))
  assert.equal(overlay.lastOwnEtag, "e1")

  // ServerSnapshot(snapshotSeq <= 30): stale read keeps sentFields!
  const stale = transitionOverlay(id, overlay, {
    type: "server_snapshot",
    present: true,
    asset: makeAsset("box", { etag: "e0", fields: { instructions: "" } }),
    prevAssetEtag: "e0",
    snapshotSeq: 29,
    wholeSnapshotSeq: 29,
  })
  assert.equal(stale.overlay.kind, "writing")
  assert.equal(stale.overlay.sentFields.instructions, "hello")
  assert.equal(stale.effects[0].runTypedOver, false)

  // ServerSnapshot(own intermediate etag `between`): keeps newer write protected!
  const w2 = transitionOverlay(id, overlay, { type: "user_write", fields: { instructions: "hello 2" }, baseRev: "e1" }).overlay
  const w2Acked = transitionOverlay(id, w2, { type: "server_ack", op: "write", ackSeq: 40, etag: "e2" }).overlay
  const betweenSnap = transitionOverlay(id, w2Acked, {
    type: "server_snapshot",
    present: true,
    asset: makeAsset("box", { etag: "e1", fields: { instructions: "hello" } }),
    prevAssetEtag: "e0",
    snapshotSeq: 41,
    wholeSnapshotSeq: 41,
  })
  assert.equal(betweenSnap.overlay.kind, "writing")
  assert.equal(betweenSnap.overlay.sentFields.instructions, "hello 2", "own older etag e1 recognized as between")

  // ServerSnapshot(fresh etag e2, snapshotSeq > 40): settles cleanly to idle!
  const freshSnap = transitionOverlay(id, w2Acked, {
    type: "server_snapshot",
    present: true,
    asset: makeAsset("box", { etag: "e2", fields: { instructions: "hello 2" } }),
    prevAssetEtag: "e0",
    snapshotSeq: 42,
    wholeSnapshotSeq: 42,
  })
  assert.equal(freshSnap.overlay.kind, "idle")
  assert.equal(freshSnap.effects[0].mine, true)
  assert.equal(freshSnap.effects[0].runTypedOver, true)

  // ServerError(write): restores failed field to fieldDrafts (only when sentFields still matches!)
  const failing = transitionOverlay(id, { kind: "idle" }, { type: "user_write", fields: { instructions: "bad" }, baseRev: "e2" }).overlay
  const failed = transitionOverlay(id, failing, {
    type: "server_error",
    op: "write",
    error: new Error("400"),
    message: "Couldn't save",
    failedFields: { instructions: "bad" },
  })
  assert.equal(failed.overlay.kind, "writing")
  assert.equal(failed.overlay.fieldDrafts.instructions, "bad")
  assert.deepEqual(failed.overlay.sentFields, {})
  assert.equal(failed.effects[0].type, "notify_error")
})

test("5x4 NodeOverlay matrix: deleting state × (UserAction, ServerAck, ServerSnapshot, ServerError)", () => {
  const id = asNodeId("n5")
  const snap = makeGoneSnapshot(id, "victim")
  const del = transitionOverlay(id, { kind: "idle" }, {
    type: "user_delete",
    serverName: "victim",
    snapshot: snap,
    startedSeq: 10,
    baseRev: "e0",
  }).overlay
  assert.equal(del.kind, "deleting")

  // UserAction(undo_restore): restores record in creating(submitting)
  const restored = transitionOverlay(id, del, { type: "user_undo_restore", tempId: asNodeId("n6"), snapshot: snap })
  assert.equal(restored.overlay.kind, "creating")
  assert.equal(restored.effects[0].type, "restore_node")

  // ServerAck(delete): sets ackSeq
  const acked = transitionOverlay(id, del, { type: "server_ack", op: "delete", ackSeq: 20 })
  assert.equal(acked.overlay.kind, "deleting")
  assert.equal(acked.overlay.ackSeq, 20)
  assert.deepEqual(acked.effects, [])

  // ServerSnapshot(!present): drops tombstone
  const gone = transitionOverlay(id, acked.overlay, { type: "server_snapshot", present: false, snapshotSeq: 21, wholeSnapshotSeq: 21 })
  assert.equal(gone.dropRecord, true)

  // ServerError(delete): restores node + notifies error
  const err = transitionOverlay(id, del, { type: "server_error", op: "delete", error: new Error("403"), message: "Couldn't delete" })
  assert.equal(err.overlay.kind, "idle")
  assert.equal(err.effects[0].type, "restore_node")
  assert.equal(err.effects[1].type, "notify_error")
})

// ─── 2. Historical E2E Race Regression Replays ──────────────────────────────

test("e2e 43722005881: delete in flight + concurrent recreate before DELETE ack sets sawConcurrentRecreate and triggers read_whole_project on ack", () => {
  const id = asNodeId("del-race")
  const snap = makeGoneSnapshot(id, "hero")
  let overlay = transitionOverlay(id, { kind: "idle" }, {
    type: "user_delete",
    serverName: "hero",
    snapshot: snap,
    startedSeq: 10,
    baseRev: "e1",
  }).overlay

  // Stale read begun BEFORE delete started (seq 9 <= 10): ignored, does not flag concurrent recreate
  const rStale = transitionOverlay(id, overlay, {
    type: "server_snapshot",
    present: true,
    asset: makeAsset("hero"),
    snapshotSeq: 9,
    wholeSnapshotSeq: 9,
  })
  assert.equal(rStale.overlay.sawConcurrentRecreate, false)

  // Post-delete read begun AFTER delete started (seq 12 > 10) BEFORE DELETE ack: flags sawConcurrentRecreate!
  const rConcurrent = transitionOverlay(id, rStale.overlay, {
    type: "server_snapshot",
    present: true,
    asset: makeAsset("hero", { etag: "e-new-writer" }),
    snapshotSeq: 12,
    wholeSnapshotSeq: 12,
  })
  assert.equal(rConcurrent.overlay.kind, "deleting")
  assert.equal(rConcurrent.overlay.sawConcurrentRecreate, true)
  assert.equal(rConcurrent.dropRecord, undefined)

  // DELETE acks at seq 15 -> MUST emit read_whole_project so the other writer's recreated hero loads!
  const rAck = transitionOverlay(id, rConcurrent.overlay, { type: "server_ack", op: "delete", ackSeq: 15 })
  assert.equal(rAck.overlay.ackSeq, 15)
  assert.equal(rAck.overlay.sawConcurrentRecreate, false)
  assert.deepEqual(rAck.effects, [{ type: "read_whole_project" }])

  // Fresh read begun at seq 16 > 15 drops the tombstone so reconcileSnapshot spawns fresh idle hero!
  const records = new Map([[id, { ...snap.record, overlay: rAck.overlay }]])
  const recreated = makeAsset("hero", { etag: "e-new-writer" })
  const res = reconcileSnapshot(records, makeSnapshot([recreated], { began: 16, wholeBegan: 16 }))
  assert.equal(res.nextRecords.has(id), false, "tombstone dropped")
  assert.deepEqual(res.freshAssets.map((a) => a.name), ["hero"], "recreated hero spawned fresh")
})

test("e2e 44082601717: partial offline read omitting a box whose rename is in flight or acked never drops the box", () => {
  const id = asNodeId("offline-rename")
  const orig = createIdleRecord(id, makeAsset("photo"), { x: 0, y: 0, w: 240 })
  const renaming = transitionOverlay(id, orig.overlay, {
    type: "user_rename",
    fromName: "photo",
    toName: "portrait",
    currentServerName: "photo",
    baseRev: "e1",
  }).overlay
  const acked = transitionOverlay(id, renaming, { type: "server_ack", op: "rename", ackSeq: 50, serverName: "portrait" }).overlay

  // Partial read begun AFTER ack (began=55) whose wholeBegan is still 10 (<= 50) omits `portrait` completely!
  const records = new Map([[id, { ...orig, localName: "portrait", serverName: "portrait", overlay: acked }]])
  const res = reconcileSnapshot(records, makeSnapshot([makeAsset("other")], { began: 55, wholeBegan: 10 }))

  assert.equal(res.nextRecords.has(id), true, "renamed box stays alive on partial read omitting it")
  assert.equal(res.nextRecords.get(id).overlay.kind, "renaming")
  assert.equal(res.effects.some((e) => e.type === "remove_node"), false)
})

test("e2e 44094179191: server snapshot still containing old name while rename is in flight never spawns duplicate box", () => {
  const id = asNodeId("dup-rename")
  const orig = createIdleRecord(id, makeAsset("named"), { x: 0, y: 0, w: 240 })
  const renaming = transitionOverlay(id, orig.overlay, {
    type: "user_rename",
    fromName: "named",
    toName: "renamed",
    currentServerName: "named",
    baseRev: "e1",
  }).overlay
  const records = new Map([[id, { ...orig, localName: "renamed", overlay: renaming }]])

  const res = reconcileSnapshot(records, makeSnapshot([makeAsset("named")], { began: 20, wholeBegan: 20 }))
  assert.equal(res.nextRecords.size, 1)
  assert.equal(res.nextRecords.get(id).localName, "renamed")
  assert.deepEqual(res.freshAssets, [], "old server name `named` must never spawn duplicate box")
})

test("e2e 44122550502: stale read begun before write ack cannot clear sentFields or trigger typedOver", () => {
  const id = asNodeId("space-trim")
  let overlay = transitionOverlay(id, { kind: "idle" }, {
    type: "user_write",
    fields: { instructions: "A " },
    baseRev: "e0",
  }).overlay
  overlay = transitionOverlay(id, overlay, { type: "user_draft", field: "instructions", value: "A harbour", baseRev: "e0" }).overlay
  overlay = transitionOverlay(id, overlay, { type: "server_ack", op: "write", ackSeq: 100, etag: "e1" }).overlay

  // Stale read (seq 99 <= 100) with trimmed server value "A" must NOT clear sentFields or run typedOver!
  const stale = transitionOverlay(id, overlay, {
    type: "server_snapshot",
    present: true,
    asset: makeAsset("box", { etag: "e1", fields: { instructions: "A" } }),
    prevAssetEtag: "e0",
    snapshotSeq: 99,
    wholeSnapshotSeq: 99,
  })
  assert.equal(stale.overlay.kind, "writing")
  assert.equal(stale.overlay.sentFields.instructions, "A ")
  assert.equal(stale.overlay.fieldDrafts.instructions, "A harbour")
  assert.equal(stale.effects[0].runTypedOver, false)
})

test("#4473 rename-state-reuse: image_3 -> person_1 + immediate new image_3 live under distinct NodeIds with zero leakage", () => {
  const id1 = asNodeId("n1")
  const id2 = asNodeId("n2")
  const rich = makeAsset("image_3", { etag: "e-rich", making: [42], fields: { instructions: "samurai" } })
  const r1Base = createIdleRecord(id1, rich, { x: 600, y: 0, w: 240 })
  const r1Overlay = transitionOverlay(id1, r1Base.overlay, {
    type: "user_rename",
    fromName: "image_3",
    toName: "person_1",
    currentServerName: "image_3",
    baseRev: "e-rich",
  }).overlay
  const rec1 = { ...r1Base, localName: "person_1", asset: deriveEffectiveAsset(rich, r1Overlay, "person_1"), overlay: r1Overlay }

  const blank = makeAsset("image_3", { etag: undefined, fields: { node_kind: "image" } })
  const r2Overlay = transitionOverlay(id2, { kind: "idle" }, {
    type: "user_create",
    tempId: id2,
    localName: "image_3",
    initialAsset: blank,
  }).overlay
  const rec2 = {
    id: id2,
    localName: "image_3",
    serverName: null,
    asset: blank,
    overlay: r2Overlay,
    pose: { kind: "synced", card: { x: 900, y: 0, w: 240 } },
    render: QUIET_RENDER,
    ui: {},
  }

  // Stale read containing old rich image_3 routes run #42 to id1 (person_1) and never pollutes id2 (image_3)!
  const staleRes = reconcileSnapshot(new Map([[id1, rec1], [id2, rec2]]), makeSnapshot([rich], { began: 15, wholeBegan: 5 }))
  assert.equal(staleRes.nextRecords.size, 2)
  assert.equal(staleRes.freshAssets.length, 0)
  assert.equal(staleRes.activeRunOwners.get(42), id1, "run #42 stays owned by person_1")
  assert.equal(staleRes.nextRecords.get(id2).asset.fields.instructions, undefined, "new image_3 stays blank")

  // Ack both at seq 20 and 22, then deliver partial read (wholeBegan=5, began=25) with BOTH person_1 and fresh image_3:
  const rec1Acked = {
    ...rec1,
    serverName: "person_1",
    overlay: transitionOverlay(id1, rec1.overlay, { type: "server_ack", op: "rename", ackSeq: 20, serverName: "person_1" }).overlay,
  }
  const rec2Acked = {
    ...rec2,
    serverName: "image_3",
    overlay: transitionOverlay(id2, rec2.overlay, { type: "server_ack", op: "create", ackSeq: 22, serverName: "image_3", etag: "e-fresh" }).overlay,
  }
  const partialRes = reconcileSnapshot(
    new Map([[id1, rec1Acked], [id2, rec2Acked]]),
    makeSnapshot(
      [
        { ...rich, name: "person_1", etag: "e-p1" },
        makeAsset("image_3", { etag: "e-fresh", fields: { node_kind: "image" } }),
      ],
      { began: 25, wholeBegan: 5 },
    ),
  )
  assert.equal(partialRes.nextRecords.get(id1).overlay.kind, "idle", "person_1 settles on partial read once new image_3 is settled")
  assert.equal(partialRes.nextRecords.get(id2).overlay.kind, "idle", "new image_3 settles on partial read")
})

// ─── 3. RenderOverlay & PoseOverlay FSM Tests ───────────────────────────────

test("RenderOverlay: stays remote output clears glimpse immediately vs absent arriving output keeps arriving state", () => {
  const streamingRun = {
    id: "run-7",
    project_id: "p1",
    number: 7,
    status: "in_progress",
    output: [{ name: "image", index: 0, rev: 1, url: "/preview/7", media_type: "image/png" }],
  }
  const step1 = reconcileRenderFromRun(QUIET_RENDER, streamingRun, {
    making: [7],
    shownAbsent: false,
  })
  assert.equal(step1.render.kind, "streaming")
  assert.equal(glimpseOf({ render: step1.render })?.number, 7)

  // Case A: completed with `stays: true` (remote output, no local download owed) -> clears glimpse immediately!
  const completedStays = {
    id: "run-7",
    project_id: "p1",
    number: 7,
    status: "completed",
    output: [{ name: "image", index: 0, rev: 2, stays: true, media_type: "image/png" }],
  }
  assert.equal(hasArrivingOutput(completedStays), false)
  const stepStays = reconcileRenderFromRun(step1.render, completedStays, {
    making: [],
    shownAbsent: true,
    currentRunNumber: 7,
  })
  assert.equal(stepStays.render.kind, "quiet")
  assert.equal(glimpseOf({ render: stepStays.render }), undefined)
  assert.equal(stepStays.nextRun, undefined)

  // Case B: completed with local download still owed (`!stays && !checkpoint && !url`) -> enters arriving!
  const completedArriving = {
    id: "run-7",
    project_id: "p1",
    number: 7,
    status: "completed",
    output: [{ name: "image", index: 0, rev: 2, media_type: "image/png" }],
  }
  assert.equal(hasArrivingOutput(completedArriving), true)
  const stepArriving = reconcileRenderFromRun(step1.render, completedArriving, {
    making: [],
    shownAbsent: true,
    currentRunNumber: 7,
  })
  assert.equal(stepArriving.render.kind, "arriving")
  assert.equal(glimpseOf({ render: stepArriving.render })?.number, 7)
})

test("RenderOverlay: startRender -> ack -> cancelTake -> revertCancelTake -> cancelRender -> snapshot settle", () => {
  let render = startRenderOverlay(QUIET_RENDER, { takeId: "t1", watchTakeId: "t1" })
  assert.equal(isRenderAsked({ render }), true)
  assert.equal(render.kind, "queued")

  render = ackRenderOverlay(render, { takeId: "t1", ackSeq: 50 })
  assert.equal(render.askSeq, 50)
  assert.equal(render.takes[0].ackSeq, 50)

  const canceled = cancelTakeOptimistic(render, { takeId: "t1", clearWatch: true, isSoleWork: true, runNumber: 9 })
  assert.equal(isRenderCanceling({ render: canceled }), true)
  assert.ok(canceled.suppressedTakes.has("t1"))

  const reverted = revertCancelTakeOverlay(canceled, {
    takeId: "t1",
    wasWatch: "t1",
    removedTake: { id: "t1", ackSeq: 50 },
    priorCanceling: false,
    runSettled: false,
  })
  assert.equal(isRenderCanceling({ render: reverted }), false)
  assert.equal(reverted.watchTakeId, "t1")
  assert.equal(reverted.suppressedTakes.has("t1"), false)

  const cancelAll = cancelRenderOptimistic(reverted, { busy: true, clearWatch: true })
  assert.equal(isRenderCanceling({ render: cancelAll }), true)

  const snapSettled = reconcileRenderFromSnapshot(cancelAll, makeAsset("hero", { making: [], takes: [] }), {
    snapshotSeq: 60,
    queued: false,
    here: false,
    madeHere: false,
  })
  assert.equal(snapSettled.render.kind, "quiet")
  assert.equal(isRenderCanceling({ render: snapSettled.render }), false)
})

test("PoseOverlay: synced -> dragging -> moving(queued -> in_flight -> acked) -> stale echo masked -> matching echo synced", () => {
  const c0 = { x: 0, y: 0, w: 240 }
  const c1 = { x: 300, y: 100, w: 240 }

  let pose = { kind: "synced", card: c0 }
  pose = startDragPose(pose, c0)
  assert.equal(pose.kind, "dragging")

  const canceled = cancelDragPose(pose)
  assert.equal(canceled.pose.kind, "synced")
  assert.deepEqual(canceled.origin, c0)

  pose = queueMovePose(canceled.pose, c1, { from: undefined, baseCanvasSeq: 1, edit: "e1" })
  assert.equal(pose.kind, "moving")
  assert.equal(pose.stage, "queued")

  pose = markMoveInFlightPose(pose)
  assert.equal(pose.stage, "in_flight")

  const acked = ackMovePose(pose, { sentTarget: c1, sentEdits: new Set(["e1"]), ackSeq: 10, ackAt: 1000 })
  pose = acked.pose
  assert.equal(pose.stage, "acked")

  // Stale applyCanvas with old c0 keeps mask active
  const staleCanvas = reconcilePoseFromCanvas(pose, c0, 0)
  assert.equal(staleCanvas.pose.kind, "moving")
  assert.equal(staleCanvas.applyCard, undefined)

  // Stale applyRows with old c0 keeps mask active
  const staleRow = reconcilePoseFromRow(staleCanvas.pose, c0)
  assert.equal(staleRow.masked, true)
  assert.equal(staleRow.pose.kind, "moving")

  // Matching echo c1 clears mask cleanly without re-settling
  const matched = reconcilePoseFromRow(staleRow.pose, c1)
  assert.equal(matched.masked, true)
  assert.equal(matched.pose.kind, "synced")
  assert.deepEqual(matched.pose.card, c1)

  // fellBehind clears acked mask directly to synced
  const ackedAgain = ackMovePose(queueMovePose({ kind: "synced", card: c0 }, c1, { baseCanvasSeq: 2 }), {
    sentTarget: c1,
    sentEdits: EMPTY_SET,
    ackSeq: 11,
    ackAt: 1001,
  }).pose
  assert.equal(clearAckedPoseMask(ackedAgain).kind, "synced")

  // failMove reverts to fallbackCard
  const inFlight = markMoveInFlightPose(queueMovePose({ kind: "synced", card: c0 }, c1, { baseCanvasSeq: 3 }))
  const failed = failMovePose(inFlight, c1, c0)
  assert.equal(failed.kind, "synced")
  assert.deepEqual(failed.card, c0)
})

// ─── 4. Adversarial Review P0 & P1 Regression Tests ─────────────────────────

test("P0-1: failed deleteAsset purges tombstone and restores node onto Board (shifting colliding reused name)", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")
  const { nextProjectOrder } = await loadTs("api/projectOrder.ts")

  let rejectDelete
  const serverNames = new Set(["hero"])
  const client = {
    deleteAsset: () => new Promise((_, rej) => { rejectDelete = rej }),
    newAsset: async (_p, _o, body) => {
      const assigned = serverNames.has(body.name) ? `${body.name}_2` : body.name
      serverNames.add(assigned)
      return { name: assigned, etag: "etag-new", kept: {} }
    },
    moveCards: async () => ({ seq: 2, kept: {} }),
  }
  const queue = []
  let busy = false
  const pump = () => {
    if (busy || !queue.length) return
    busy = true
    const act = queue.shift()
    Promise.resolve()
      .then(() => act.send(new AbortController().signal, "a1"))
      .then((res) => { act.done?.(res); busy = false; pump() }, (err) => { act.refused?.(err); busy = false; pump() })
  }
  const outbox = { add: (a) => { queue.push(a); pump() }, owing: () => () => {}, wait: () => Promise.resolve() }

  const store = new CanvasStore(client, outbox, "proj-p01", [])
  const board = new Board()
  store.attach(board)
  store.applyCanvas({ hero: { x: 100, y: 120, w: 300 } }, 1, 1)
  const b0 = nextProjectOrder()
  store.applyState({
    id: "proj-p01",
    assets: [makeAsset("hero", { etag: "e-hero", fields: { instructions: "original hero" } })],
    entities: [],
    began: b0,
    wholeBegan: b0,
  })

  // Delete hero -> hidden from Board & byLocalName
  store.remove(["hero"])
  assert.equal(store.get("hero"), undefined)
  assert.equal(board.byName("hero"), undefined)

  // Another node reuses "hero" while delete is still in flight!
  store.place("hero", { asset: makeAsset("", { fields: { instructions: "fresh" } }) }, { x: 500, y: 120, w: 300 }, (at) => client.newAsset("proj-p01", "o1", { name: "hero", at }), () => {})
  assert.ok(board.byName("hero"))
  await new Promise((r) => setTimeout(r, 10))

  // Server refuses DELETE -> original hero MUST be visibly restored on Board AND new node shifted cleanly (neither hidden nor orphaned)!
  rejectDelete(new Error("delete refused"))
  await new Promise((r) => setTimeout(r, 20))

  assert.ok(store.get("hero"), "restored hero exists in store")
  assert.ok(board.byName("hero"), "restored hero is visible on Board")
  assert.equal(store.valueOf("hero", "instructions"), "original hero")
  assert.ok(store.get("hero_2"), "colliding new node shifted to hero_2")
  assert.ok(board.byName("hero_2"), "shifted colliding node remains visible on Board")
  assert.equal(store.valueOf("hero_2", "instructions"), "fresh")
  store.retire()
})

test("P0-2: renaming a creating(submitting) node tracks pendingRename and transitions cleanly into renaming on create ack", () => {
  const id = asNodeId("c-ren")
  let overlay = transitionOverlay(id, { kind: "idle" }, {
    type: "user_create",
    tempId: id,
    initialAsset: makeAsset("image_1", { tool: "flux-2/image" }),
  }).overlay
  assert.equal(overlay.kind, "creating")
  assert.equal(overlay.stage, "submitting")

  // User renames before create ack arrives
  overlay = transitionOverlay(id, overlay, {
    type: "user_rename",
    fromName: "image_1",
    toName: "portrait",
    currentServerName: null,
    baseRev: null,
  }).overlay
  assert.equal(overlay.kind, "creating")
  assert.equal(overlay.pendingRename?.draftName, "portrait")
  assert.equal(overlay.pendingRename?.inFlightCount, 1)

  // Create ack arrives -> transitions directly into `renaming(in_flight)` targeting `portrait`!
  const acked = transitionOverlay(id, overlay, {
    type: "server_ack",
    op: "create",
    ackSeq: 20,
    serverName: "image_1",
    etag: "etag-c1",
  })
  assert.equal(acked.overlay.kind, "renaming")
  assert.equal(acked.overlay.fromServerName, "image_1")
  assert.equal(acked.overlay.draftName, "portrait")
  assert.equal(acked.overlay.stage, "in_flight")
  assert.equal(acked.overlay.inFlightCount, 1)

  // Rename ack arrives -> transitions to `renaming(acked)` cleanly
  const renAck = transitionOverlay(id, acked.overlay, {
    type: "server_ack",
    op: "rename",
    ackSeq: 25,
    serverName: "portrait",
  })
  assert.equal(renAck.overlay.kind, "renaming")
  assert.equal(renAck.overlay.stage, "acked")
  assert.equal(renAck.overlay.seq, 25)
})

test("P0-3: chained rename A -> B -> C where A -> B fails keeps draftName/localName as C while B -> C executes against A", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")
  const { nextProjectOrder } = await loadTs("api/projectOrder.ts")

  const sentRenames = []
  let rejectFirst
  let resolveSecond
  const client = {
    rename(_p, from, to) {
      sentRenames.push({ from, to })
      if (sentRenames.length === 1) return new Promise((_, rej) => { rejectFirst = rej })
      return new Promise((res) => { resolveSecond = res })
    },
  }
  const queue = []
  let busy = false
  const pump = () => {
    if (busy || !queue.length) return
    busy = true
    const act = queue.shift()
    Promise.resolve()
      .then(() => act.send(new AbortController().signal, `a-${sentRenames.length}`))
      .then((res) => { act.done?.(res); busy = false; pump() }, (err) => { act.refused?.(err); busy = false; pump() })
  }
  const outbox = { add: (a) => { queue.push(a); pump() }, owing: () => () => {}, wait: () => Promise.resolve() }

  const store = new CanvasStore(client, outbox, "proj-p03", [])
  const board = new Board()
  store.attach(board)
  store.applyCanvas({ A: { x: 0, y: 0, w: 240 } }, 1, 1)
  const b0 = nextProjectOrder()
  store.applyState({ id: "proj-p03", assets: [makeAsset("A")], entities: [], began: b0, wholeBegan: b0 })

  store.openName("A"); store.acceptName("A", "B")
  store.openName("B"); store.acceptName("B", "C")
  await new Promise((r) => setTimeout(r, 10))
  assert.deepEqual(sentRenames, [{ from: "A", to: "B" }])

  // First rename A -> B fails! Must keep localName="C" and draftName="C", and send second rename A -> C!
  rejectFirst(new Error("B taken"))
  await new Promise((r) => setTimeout(r, 15))
  assert.equal(store.get("C")?.localName, "C")
  assert.equal(store.get("C")?.overlay.kind, "renaming")
  assert.equal(store.get("C")?.overlay.draftName, "C")
  assert.deepEqual(sentRenames, [{ from: "A", to: "B" }, { from: "A", to: "C" }])

  resolveSecond({ from: "A", to: "C", versions: 0 })
  await new Promise((r) => setTimeout(r, 15))
  assert.equal(store.get("C")?.serverName, "C")
  assert.equal(store.get("C")?.overlay.stage, "acked")
  store.retire()
})

test("P0-4: serverLookupName never steals reused fromServerName/intermediateNames and never falls back after acked whole snapshot", () => {
  const id1 = asNodeId("ren-1")
  const id2 = asNodeId("new-2")
  const r1 = {
    ...createIdleRecord(id1, makeAsset("image_3", { making: [42] }), { x: 0, y: 0, w: 240 }),
    localName: "person_1",
    serverName: "image_3",
    overlay: {
      kind: "renaming",
      fromServerName: "image_3",
      intermediateNames: new Set(["mid_name"]),
      draftName: "person_1",
      baseRev: "e1",
      stage: "in_flight",
      inFlightCount: 1,
      seq: NOT_YET,
    },
  }
  const r2 = createIdleRecord(id2, makeAsset("image_3", { making: [99] }), { x: 400, y: 0, w: 240 })
  const records = new Map([[id1, r1], [id2, r2]])
  const snap = makeSnapshot([makeAsset("image_3", { making: [99] })], { began: 30, wholeBegan: 30 })

  // r1 must NOT steal r2's `image_3` asset or run #99!
  assert.equal(serverLookupName(r1, snap, records), "person_1")
  const res = reconcileSnapshot(records, snap)
  assert.equal(res.activeRunOwners.get(99), id2, "run #99 belongs strictly to r2, never stolen by r1")

  // Once r1 is acked at seq 20 and wholeBegan=30 > 20 omits person_1 (deleted on server), must NOT fall back to fromServerName even if unowned!
  const r1Acked = { ...r1, serverName: "person_1", overlay: { ...r1.overlay, stage: "acked", inFlightCount: 0, seq: 20 } }
  const soloRecords = new Map([[id1, r1Acked]])
  assert.equal(serverLookupName(r1Acked, snap, soloRecords), "person_1")
  const resDeleted = reconcileSnapshot(soloRecords, snap)
  assert.equal(resDeleted.nextRecords.has(id1), false, "acked rename absent from newer whole snapshot drops cleanly")
})

test("P0-5: reconcilePoseFromCanvas & reconcilePoseFromRow retire acked move masks on strictly newer remote moves", () => {
  const c0 = { x: 0, y: 0, w: 240 }
  const c1 = { x: 100, y: 100, w: 240 }
  const cRemote = { x: 500, y: 400, w: 240 }

  const acked = ackMovePose(queueMovePose({ kind: "synced", card: c0 }, c1, { baseCanvasSeq: 1 }), {
    sentTarget: c1,
    sentEdits: EMPTY_SET,
    ackSeq: 10,
    ackAt: 1000,
    ackCanvasSeq: 5,
  }).pose
  assert.equal(acked.kind, "moving")
  assert.equal(acked.stage, "acked")

  // Stale applyCanvas (began <= ackAt) keeps mask
  const staleCanvas = reconcilePoseFromCanvas(acked, c0, 999)
  assert.equal(staleCanvas.pose.kind, "moving")
  assert.equal(staleCanvas.applyCard, undefined)

  // Fresh applyCanvas (began > ackAt) retires mask and adopts remote position!
  const freshCanvas = reconcilePoseFromCanvas(acked, cRemote, 1050)
  assert.equal(freshCanvas.pose.kind, "synced")
  assert.deepEqual(freshCanvas.pose.card, cRemote)
  assert.deepEqual(freshCanvas.applyCard, cRemote)

  // Stale applyRows (rowSeq <= ackCanvasSeq) keeps mask
  const staleRow = reconcilePoseFromRow(acked, c0, 5)
  assert.equal(staleRow.pose.kind, "moving")
  assert.equal(staleRow.masked, true)

  // Newer applyRows (rowSeq > ackCanvasSeq) retires mask and adopts remote row!
  const freshRow = reconcilePoseFromRow(acked, cRemote, 6)
  assert.equal(freshRow.pose.kind, "synced")
  assert.deepEqual(freshRow.pose.card, cRemote)
  assert.deepEqual(freshRow.applyCard, cRemote)
  assert.equal(freshRow.masked, false)
})

test("P1-1 & P1-2: delete tracks in-flight rename ack; landedFile creating drops after newer whole snapshot; writing ownEtags retires cleanly", () => {
  const id = asNodeId("p1-del")
  const snap = makeGoneSnapshot(id, "old_name")
  const deleting = transitionOverlay(id, { kind: "idle" }, {
    type: "user_delete",
    serverName: "old_name",
    snapshot: snap,
    startedSeq: 10,
    baseRev: "e1",
  }).overlay
  const afterRenAck = transitionOverlay(id, deleting, { type: "server_ack", op: "rename", ackSeq: 11, serverName: "new_name" })
  assert.equal(afterRenAck.overlay.kind, "deleting")
  assert.equal(afterRenAck.overlay.serverName, "new_name")

  // P1-2a: creating(acked) with landedFile drops once wholeSnapshotSeq > seq and !present
  const idLand = asNodeId("p1-land")
  const landed = {
    kind: "creating",
    tempId: idLand,
    stage: "acked",
    seq: 20,
    landedFile: { sha256: "a".repeat(64), field: "image" },
  }
  const partialAbsent = transitionOverlay(idLand, landed, {
    type: "server_snapshot",
    present: false,
    snapshotSeq: 25,
    wholeSnapshotSeq: 15,
  })
  assert.equal(partialAbsent.dropRecord, undefined, "partial snapshot preserves landedFile creating record")
  const wholeAbsent = transitionOverlay(idLand, landed, {
    type: "server_snapshot",
    present: false,
    snapshotSeq: 25,
    wholeSnapshotSeq: 25,
  })
  assert.equal(wholeAbsent.dropRecord, true, "newer whole snapshot drops absent landedFile creating record")

  // P1-2b: writing overlay with patch ownEtag retires cleanly to idle once snapshotSeq > maxPatchSeq
  const idPatch = asNodeId("p1-patch")
  let w = transitionOverlay(idPatch, { kind: "idle" }, {
    type: "user_overlay_patch",
    patchId: 1,
    row: { pinned: true },
    baseRev: "e0",
  }).overlay
  w = transitionOverlay(idPatch, w, { type: "server_ack", op: "patch", patchId: 1, ackSeq: 30, etag: "e-patch-1" }).overlay
  assert.equal(w.kind, "writing")
  // Stale snapshot (seq 29 <= 30) keeps patch + ownEtag
  const wStale = transitionOverlay(idPatch, w, {
    type: "server_snapshot",
    present: true,
    asset: makeAsset("p", { etag: "e0" }),
    prevAssetEtag: "e0",
    snapshotSeq: 29,
    wholeSnapshotSeq: 29,
  })
  assert.equal(wStale.overlay.kind, "writing")
  assert.equal(wStale.overlay.ownEtags.has("e-patch-1"), true)
  // Fresh snapshot (seq 31 > 30) retires patch & ownEtags back to idle
  const wFresh = transitionOverlay(idPatch, wStale.overlay, {
    type: "server_snapshot",
    present: true,
    asset: makeAsset("p", { etag: "e-patch-1", pinned: true }),
    prevAssetEtag: "e0",
    snapshotSeq: 31,
    wholeSnapshotSeq: 31,
  })
  assert.equal(wFresh.overlay.kind, "idle")
})

test("P1-4 & P1-5: write()/patchInTurn() settle on deleted node; external rename preserves unsaved writing drafts", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")
  const { nextProjectOrder } = await loadTs("api/projectOrder.ts")

  // Manual-step outbox so we can delete the node before its queued write/patch runs!
  const pendingActions = []
  const manualOutbox = {
    add: (act) => { pendingActions.push(act) },
    owing: () => () => {},
    wait: () => Promise.resolve(),
  }
  const client = {
    patchAsset: async () => ({ etag: "e1", fields: {}, heads: [] }),
    deleteAsset: async (_p, name) => ({ name }),
  }
  const store = new CanvasStore(client, manualOutbox, "proj-p14", [])
  const board = new Board()
  store.attach(board)
  store.applyCanvas({ a: { x: 100, y: 100, w: 240 }, b: { x: 500, y: 100, w: 240 } }, 1, 1)
  const b0 = nextProjectOrder()
  store.applyState({
    id: "proj-p14",
    assets: [
      makeAsset("a", { fields: { instructions: "init" } }),
      makeAsset("b", { fields: { instructions: "draft base" } }),
    ],
    entities: [],
    began: b0,
    wholeBegan: b0,
  })

  // Queue write & patchInTurn on "a", then delete "a" before outbox drains!
  const writeP = store.setField("a", "instructions", "never lands")
  const patchP = store.patchInTurn("a", { instructions: "also never lands" })
  store.remove(["a"])

  // Drain queued actions -> both Promises MUST settle (never hang!)
  for (const act of pendingActions.splice(0)) {
    const res = await act.send(new AbortController().signal, "a1")
    act.done?.(res)
  }
  assert.equal(await writeP, true, "write() resolves cleanly when node is gone")
  await assert.rejects(patchP, /was deleted/, "patchInTurn() rejects cleanly when node is gone")

  // P1-5: External rename of "b" -> "b_ext" while user has unsaved typing draft preserves draft!
  store.setDraft("b", "instructions", "unsaved typing draft")
  assert.equal(store.get("b")?.overlay.kind, "writing")
  store.applyRows({ b_ext: { x: 500, y: 100, w: 240 } }, 5)
  const b1 = nextProjectOrder()
  store.applyState({
    id: "proj-p14",
    assets: [makeAsset("b_ext", { etag: "e-ext", fields: { instructions: "draft base" } })],
    entities: [],
    began: b1,
    wholeBegan: b1,
  })
  assert.equal(store.get("b"), undefined)
  assert.equal(store.valueOf("b_ext", "instructions"), "unsaved typing draft", "external rename preserves writing draft")
  store.retire()
})

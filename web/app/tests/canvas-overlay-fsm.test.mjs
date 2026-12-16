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

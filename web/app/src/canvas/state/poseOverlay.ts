import type { Card } from "../../api/calcifer"
import type { MutationSeq, PoseOverlay } from "./types"

export const samePlace = (a: { x: number; y: number }, b: { x: number; y: number }): boolean =>
  Math.abs(a.x - b.x) < 0.01 && Math.abs(a.y - b.y) < 0.01

export const sameCard = (a: Card, b: Card): boolean =>
  samePlace(a, b) &&
  (a.w == null || b.w == null || Math.abs(a.w - b.w) < 0.01) &&
  (a.attached_to ?? null) === (b.attached_to ?? null) &&
  Boolean(a.collapsed) === Boolean(b.collapsed)

export function cardOfPose(pose: PoseOverlay): Card {
  switch (pose.kind) {
    case "synced":
      return pose.card
    case "dragging":
      return pose.current
    case "moving":
      return pose.target
  }
}

export function isPoseDragging(pose: PoseOverlay): boolean {
  return pose.kind === "dragging"
}

export function isPoseQueuedOrInFlight(pose: PoseOverlay): boolean {
  return pose.kind === "moving" && (pose.stage === "queued" || pose.stage === "in_flight")
}

export function startDragPose(pose: PoseOverlay, origin: Card): PoseOverlay {
  return { kind: "dragging", origin: { ...origin }, current: { ...cardOfPose(pose), x: origin.x, y: origin.y } }
}

export function cancelDragPose(pose: PoseOverlay): { pose: PoseOverlay; origin: Card | null } {
  if (pose.kind !== "dragging") return { pose, origin: null }
  return { pose: { kind: "synced", card: pose.origin }, origin: pose.origin }
}

export function queueMovePose(
  prev: PoseOverlay,
  target: Card,
  opts: { from?: Card | null; baseCanvasSeq: number; edit?: string | null },
): PoseOverlay {
  const edits = new Set(prev.kind === "moving" ? prev.edits : [])
  if (opts.edit) edits.add(opts.edit)

  let from: Card | null | undefined
  let baseCanvasSeq: number
  if (opts.from === undefined) {
    // User move always wins.
    from = undefined
    baseCanvasSeq = opts.baseCanvasSeq
  } else if (prev.kind === "moving" && prev.stage !== "acked") {
    // Keep earlier user-move or auto-layout provenance while move is still pending.
    from = prev.from
    baseCanvasSeq = prev.baseCanvasSeq
  } else {
    from = opts.from
    baseCanvasSeq = opts.baseCanvasSeq
  }

  return {
    kind: "moving",
    target: { ...target },
    from,
    baseCanvasSeq,
    edits,
    stage: "queued",
    ackSeq: null,
  }
}

export function markMoveInFlightPose(pose: PoseOverlay): PoseOverlay {
  if (pose.kind !== "moving") return pose
  return { ...pose, stage: "in_flight" }
}

export function ackMovePose(
  pose: PoseOverlay,
  opts: {
    sentTarget: Card
    sentEdits: ReadonlySet<string>
    ackSeq: MutationSeq
    ackAt: number
    ackCanvasSeq?: number
    keptRow?: Card | null
  },
): { pose: PoseOverlay; adoptedKept?: Card } {
  if (opts.keptRow !== undefined) {
    const nextCard = opts.keptRow ?? cardOfPose(pose)
    return { pose: { kind: "synced", card: nextCard }, adoptedKept: opts.keptRow ?? undefined }
  }
  if (pose.kind !== "moving") return { pose }
  if (sameCard(pose.target, opts.sentTarget)) {
    return {
      pose: {
        ...pose,
        stage: "acked",
        edits: new Set(),
        ackSeq: opts.ackSeq,
        ackAt: opts.ackAt,
        ackCanvasSeq: opts.ackCanvasSeq,
      },
    }
  }
  // A newer local move superseded `sentTarget`; strip only the edits that went out.
  const remaining = new Set(pose.edits)
  for (const edit of opts.sentEdits) remaining.delete(edit)
  return { pose: { ...pose, edits: remaining } }
}

export function failMovePose(pose: PoseOverlay, sentTarget: Card, fallbackCard: Card): PoseOverlay {
  if (pose.kind !== "moving") return pose
  if (!sameCard(pose.target, sentTarget)) return pose
  return { kind: "synced", card: fallbackCard }
}

export function clearAckedPoseMask(pose: PoseOverlay): PoseOverlay {
  if (pose.kind === "moving" && pose.stage === "acked") {
    return { kind: "synced", card: pose.target }
  }
  return pose
}

export function reconcilePoseFromCanvas(
  pose: PoseOverlay,
  incoming: Card | undefined,
  began: number,
): { pose: PoseOverlay; applyCard?: Card } {
  if (pose.kind === "dragging") return { pose }
  if (pose.kind === "moving") {
    if (incoming && sameCard(pose.target, incoming)) {
      if (pose.stage === "acked") return { pose: { kind: "synced", card: incoming } }
      return { pose }
    }
    // Keep mask active while queued/in-flight or while the read predates ack.
    if (pose.stage !== "acked") return { pose }
    if (began <= 0 || pose.ackAt === undefined || began <= pose.ackAt) return { pose }
    // Read began strictly after ack: retire the mask and adopt incoming (or keep target if absent).
    return incoming
      ? { pose: { kind: "synced", card: incoming }, applyCard: incoming }
      : { pose: { kind: "synced", card: pose.target } }
  }
  if (!incoming) return { pose }
  if (sameCard(pose.card, incoming)) return { pose }
  return { pose: { kind: "synced", card: incoming }, applyCard: incoming }
}

export function reconcilePoseFromRow(
  pose: PoseOverlay,
  incoming: Card | null,
  rowSeq?: number,
): { pose: PoseOverlay; applyCard?: Card; masked: boolean } {
  if (pose.kind === "dragging") return { pose, masked: true }
  if (pose.kind === "moving") {
    if (incoming && sameCard(pose.target, incoming)) {
      return {
        pose: pose.stage === "acked" ? { kind: "synced", card: incoming } : pose,
        masked: true,
      }
    }
    if (
      pose.stage === "acked" &&
      rowSeq !== undefined &&
      pose.ackCanvasSeq !== undefined &&
      rowSeq > pose.ackCanvasSeq
    ) {
      return incoming
        ? { pose: { kind: "synced", card: incoming }, applyCard: incoming, masked: false }
        : { pose: { kind: "synced", card: pose.target }, masked: false }
    }
    return { pose, masked: true }
  }
  if (!incoming) return { pose, masked: false }
  return { pose: { kind: "synced", card: incoming }, applyCard: incoming, masked: false }
}

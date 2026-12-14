import type { Box } from "./graph"
import { nameKey } from "./names"

/** Horizontal latch gap between a host card's right edge and its attached text note(s). */
export const ATTACH_GAP = 16
/** Vertical spacing between multiple text notes stacked on the same host node. */
export const ATTACH_STACK_GAP = 12
/** Max horizontal distance past a host's right edge where a dragged text note snaps onto it. */
export const ATTACH_SNAP_X = 72
/** Max horizontal overlap into a host's right edge that still counts as approaching its right side. */
export const ATTACH_SNAP_INSIDE = 28
/** Vertical tolerance around a host's span (or its attached stack) for snap detection. */
export const ATTACH_SNAP_Y_PAD = 36
/** Minimum drag distance away from an attached note's latched slot to cleanly detach it. */
export const DETACH_DISTANCE = 48
/** Compact body height of a collapsed text note on the canvas. */
export const COLLAPSED_BODY_HEIGHT = 36
/** Small rightward nudge when detaching via the explicit Detach button so unlatching is immediately legible. */
export const DETACH_NUDGE_X = 16

export interface AttachableNode {
  name: string
  kind?: string
  tool?: string | null
  placing?: boolean
  attachedTo?: string | null
  collapsed?: boolean
}

export interface AttachedNoteInput {
  name: string
  w: number
  h: number
  y: number
}

export interface AttachedSlot {
  name: string
  x: number
  y: number
  w: number
  h: number
}

export interface HostCandidate {
  name: string
  box: Box
  /** Bottom Y of the host plus any already-attached notes stacked beside it. */
  stackBottom: number
  /** Y coordinate where a newly attached note would land on this host. */
  nextY: number
}

export interface SnapTarget {
  host: string
  slot: Box
  distance: number
}

/** True for a plain un-tooled Text note (subtle note styling on canvas & Focus). */
export function isPlainTextNode(node: Pick<AttachableNode, "kind" | "tool"> | undefined): boolean {
  return Boolean(node && node.kind === "text" && !node.tool)
}

/** True for any placed Text node eligible to attach to a host node's right side (not if it already hosts attached notes). */
export function canAttachNode(node: (Pick<AttachableNode, "kind" | "placing"> & { hasChildren?: boolean }) | undefined): boolean {
  return Boolean(node && node.kind === "text" && !node.placing && !node.hasChildren)
}

/** True when `host` can host `noteName` (not self, not placing, and not itself attached to another host). */
export function canHostNode(hostName: string, noteName: string, host: Pick<AttachableNode, "placing" | "attachedTo"> | undefined): boolean {
  return Boolean(host && !host.placing && nameKey(hostName) !== nameKey(noteName) && !host.attachedTo)
}

/**
 * Computes exact non-overlapping latched slots along a host card's right edge.
 * Multiple notes attached to the same host stack top-to-bottom in stable `(y, name)` order.
 */
export function computeAttachedLayouts(hostBox: Box, notes: readonly AttachedNoteInput[]): Map<string, AttachedSlot> {
  const ordered = [...notes].sort((a, b) => a.y - b.y || (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))
  const slots = new Map<string, AttachedSlot>()
  const x = Math.round(hostBox.x + hostBox.w + ATTACH_GAP)
  let cursorY = hostBox.y
  for (const note of ordered) {
    const y = Math.round(cursorY)
    slots.set(note.name, { name: note.name, x, y, w: note.w, h: note.h })
    cursorY = y + note.h + ATTACH_STACK_GAP
  }
  return slots
}

/**
 * Finds the nearest eligible host node whose right edge is within snap range of `noteBox`.
 */
export function findAttachTarget(noteName: string, noteBox: Box, candidates: readonly HostCandidate[]): SnapTarget | null {
  const noteKey = nameKey(noteName)
  const noteCenterY = noteBox.y + noteBox.h / 2
  let best: SnapTarget | null = null
  for (const candidate of candidates) {
    if (nameKey(candidate.name) === noteKey) continue
    const hostRight = candidate.box.x + candidate.box.w
    if (noteBox.x < hostRight - ATTACH_SNAP_INSIDE || noteBox.x > hostRight + ATTACH_SNAP_X) continue
    const minY = candidate.box.y - ATTACH_SNAP_Y_PAD
    const maxY = Math.max(candidate.box.y + candidate.box.h, candidate.stackBottom) + ATTACH_SNAP_Y_PAD
    if (noteCenterY < minY || noteCenterY > maxY) continue
    const slotX = Math.round(hostRight + ATTACH_GAP)
    const slotY = Math.round(candidate.nextY)
    const distance = Math.hypot(noteBox.x - slotX, noteBox.y - slotY)
    if (!best || distance < best.distance) {
      best = { host: candidate.name, slot: { x: slotX, y: slotY, w: noteBox.w, h: noteBox.h }, distance }
    }
  }
  return best
}

/** True when an attached text note has been dragged far enough from its latched slot to detach. */
export function shouldDetachOnDrag(draggedPos: { x: number; y: number }, latchedPos: { x: number; y: number }): boolean {
  return Math.hypot(draggedPos.x - latchedPos.x, draggedPos.y - latchedPos.y) >= DETACH_DISTANCE
}

/** Endpoints for the subtle latch bridge connecting a host's right edge to its attached note's left edge. */
export function connectorSegment(hostBody: Box, noteBody: Box): { x1: number; y1: number; x2: number; y2: number } {
  const noteY = noteBody.y + Math.min(18, noteBody.h / 2)
  const hostY = Math.max(hostBody.y + 12, Math.min(hostBody.y + hostBody.h - 12, noteY))
  return { x1: hostBody.x + hostBody.w, y1: hostY, x2: noteBody.x, y2: noteY }
}

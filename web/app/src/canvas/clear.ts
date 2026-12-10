import type { Box } from "./graph"
import { GAP, NARROWEST } from "./shown"

const CELL = 512
export const GLIDE_MS = 180

// What giving way costs, in the size of the box placed (its width and height averaged): moving it that far costs 1.
/** Shrinking at all costs this, and then the fraction it shrinks by: a short move beats any shrink, a long one doesn't. */
const SHRINK_AT_ALL = 0.15
/** It shrinks in these steps, to half its width at most, and never narrower than its corner pulls: then it grows back as far as it fits. */
const STEP = 0.05
const SMALLEST = 0.5
/** A smaller size is looked for no further off than this: past it, only its own size. */
const SHRUNK_NEAR = 1.5
/** Placed in a tight gap, it may shrink down to this fraction of its width to fit cleanly without shoving neighbors. */
const PUSHED_SMALLEST = 0.8
/** Past this many places looked at in nearest-clear search, nowhere near will do: it goes beside everything. */
const LOOKS = 5000
/** Maximum directional-wave steps per anchor hit. */
const MAX_WAVE = 64
/** Maximum iterative relaxation passes before deterministic escape placement guarantees zero overlaps. */
const MAX_RELAX_ITERS = 64

const finiteBox = (b: Box) =>
  Number.isFinite(b.x) && Number.isFinite(b.y) && Number.isFinite(b.w) && Number.isFinite(b.h) && b.w > 0 && b.h > 0
const overlap = (a: Box, b: Box) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h
const around = (box: Box, by: number): Box => ({ x: box.x - by, y: box.y - by, w: box.w + 2 * by, h: box.h + 2 * by })

/** Boxes by where they are, so what's under one costs what's near it, however many there are. */
export class Field {
  private cells = new Map<string, Map<string, Box>>()
  private boxes = new Map<string, Box>()

  private *cellsOf(box: Box) {
    if (!finiteBox(box)) return
    const x0 = Math.floor(box.x / CELL)
    const x1 = Math.floor((box.x + box.w) / CELL)
    const y0 = Math.floor(box.y / CELL)
    const y1 = Math.floor((box.y + box.h) / CELL)
    for (let x = x0; x <= x1; x++) {
      for (let y = y0; y <= y1; y++) yield `${x}:${y}`
    }
  }

  get size(): number {
    return this.boxes.size
  }

  entries(): IterableIterator<[string, Box]> {
    return this.boxes.entries()
  }

  /** It's here now, wherever it was. */
  add(name: string, box: Box) {
    this.remove(name)
    if (!finiteBox(box)) return
    this.boxes.set(name, box)
    for (const key of this.cellsOf(box)) {
      let cell = this.cells.get(key)
      if (!cell) this.cells.set(key, (cell = new Map()))
      cell.set(name, box)
    }
  }

  /** Where it is. */
  get(name: string): Box | undefined {
    return this.boxes.get(name)
  }

  remove(name: string) {
    const box = this.boxes.get(name)
    if (!box) return
    this.boxes.delete(name)
    for (const key of this.cellsOf(box)) this.cells.get(key)?.delete(name)
  }

  /** What `box` lies on, each once, by name. */
  under(box: Box): Map<string, Box> {
    const found = new Map<string, Box>()
    for (const key of this.cellsOf(box)) {
      for (const [name, other] of this.cells.get(key) ?? []) if (overlap(box, other)) found.set(name, other)
    }
    return found
  }

  /** The nearest place outside everything, which is always clear. */
  beside(box: Box): Box {
    if (!this.boxes.size) return { ...box }
    let left = Infinity
    let top = Infinity
    let right = -Infinity
    let bottom = -Infinity
    for (const held of this.boxes.values()) {
      if (held.x < left) left = held.x
      if (held.y < top) top = held.y
      if (held.x + held.w > right) right = held.x + held.w
      if (held.y + held.h > bottom) bottom = held.y + held.h
    }
    const ways: Box[] = [
      { ...box, x: Math.ceil(right + GAP) },
      { ...box, x: Math.floor(left - box.w - GAP) },
      { ...box, y: Math.ceil(bottom + GAP) },
      { ...box, y: Math.floor(top - box.h - GAP) },
    ]
    return ways.reduce((best, way) => (Math.hypot(way.x - box.x, way.y - box.y) < Math.hypot(best.x - box.x, best.y - box.y) ? way : best))
  }
}

/** How a box may give way, besides moving. */
export interface Give {
  /** Its height at a width: given, it may shrink to fit, keeping its picture's shape. */
  tall?: (w: number) => number
  /** Given, it stays where it is and pushes aside what it lies on, these boxes, unless one that can't be is in the way. */
  pushes?: (name: string) => boolean
  /** Where it was, as it grows: what was closer to it than a gap stays that close. */
  was?: Box
}

/** Where it goes, how wide, and the boxes pushed aside for it, by name. */
export interface Fitted extends Box {
  pushed: Map<string, Box>
  /** Nowhere near had room: it's beside everything. */
  beside?: true
}

/** Result of resolving a multi-node selection anchored together. */
export interface GroupFitted {
  anchors: Map<string, Box>
  pushed: Map<string, Box>
}

interface Size {
  w: number
  h: number
  cost: number
}

interface Look {
  cost: number
  x: number
  y: number
  /** Which size, largest first. */
  size: number
}

// Cardinal directions: right, left, down, up.
const WAYS = [0, 1, 2, 3] as const
type Way = (typeof WAYS)[number]
const OPPOSITE: readonly Way[] = [1, 0, 3, 2]

/** How far `b` must go `way` to be `sep` clear of `a` that way; 0 or less means already clear. */
function short(a: Box, b: Box, way: Way, sep: number): number {
  if (way === 0) return a.x + a.w + sep - b.x
  if (way === 1) return b.x + b.w + sep - a.x
  if (way === 2) return a.y + a.h + sep - b.y
  return b.y + b.h + sep - a.y
}

/** What's left between `a` and `b` going `way`, kept as it is if it's under a gap. */
const sepOf = (a: Box, b: Box, way: Way) => Math.min(GAP, Math.max(0, -short(a, b, way, 0)))

/** Move `b` along `way` to an exact integer coordinate at least `sep` clear of `a`. */
function placeClear(a: Box, b: Box, way: Way, sep: number): Box {
  if (way === 0) return { ...b, x: Math.max(b.x, Math.ceil(a.x + a.w + sep)) }
  if (way === 1) return { ...b, x: Math.min(b.x, Math.floor(a.x - sep - b.w)) }
  if (way === 2) return { ...b, y: Math.max(b.y, Math.ceil(a.y + a.h + sep)) }
  return { ...b, y: Math.min(b.y, Math.floor(a.y - sep - b.h)) }
}

/** Center of `box` projected onto the axis of `way`, positive along `way`. */
function centerAlong(box: Box, way: Way): number {
  if (way === 0) return box.x + box.w / 2
  if (way === 1) return -(box.x + box.w / 2)
  if (way === 2) return box.y + box.h / 2
  return -(box.y + box.h / 2)
}

/**
 * Where `box` goes to lie on nothing.
 *
 * When `pushes` is given (anchored placement):
 * 1. If `box` is squeezed in a tight gap between 2+ neighbors and a gentle shrink (down to 80%, >= NARROWEST) fits cleanly with zero pushes,
 *    it gently shrinks around its center to fit without shoving neighbors.
 * 2. Otherwise, `box` stays strictly where the user put it (`x, y` unchanged) and surrounding pushable boxes move cleanly around it with
 *    guaranteed finite convergence and zero overlaps.
 * 3. Only if an immovable (`!pushes`) box directly overlaps `box` does it try gentle shrinking first, then nearest-clear placement.
 */
export function fit(box: Box, field: Field, { tall, pushes, was }: Give = {}): Fitted {
  if (!finiteBox(box)) return { ...box, pushed: new Map() }
  // Growing (`was`), what it comes within a gap of goes as it comes, not once it's on it.
  if (!was && !field.under(box).size) return { ...box, pushed: new Map() }
  if (pushes) {
    const stayed = stay(box, field, pushes, tall, was)
    if (stayed) return stayed
  }
  return findNearestClear(box, field, tall)
}

/**
 * Resolve a multi-node selection dragged/placed together: keeps all selected nodes intact relative to each other
 * and pushes non-selected pushable boxes cleanly around the entire group.
 */
export function fitGroup(anchors: Map<string, Box>, field: Field, may: (name: string) => boolean): GroupFitted {
  if (!anchors.size) return { anchors: new Map(), pushed: new Map() }
  const valid = new Map<string, Box>()
  for (const [name, box] of anchors) {
    if (finiteBox(box)) valid.set(name, box)
  }
  if (!valid.size) return { anchors: new Map(), pushed: new Map() }
  const direct = resolveAnchored(valid, field, may)
  if (direct !== null) return { anchors: new Map(valid), pushed: direct }

  // Some anchor strictly overlaps an immovable (`!may`) box: translate the whole group minimally as a rigid unit to clear all immovable boxes.
  const immovable = new Field()
  for (const [name, box] of field.entries()) {
    if (!may(name)) immovable.add(name, box)
  }
  const shift = findGroupClearShift(valid, immovable)
  const movedAnchors = new Map<string, Box>()
  for (const [name, box] of valid) {
    movedAnchors.set(name, { ...box, x: box.x + shift.dx, y: box.y + shift.dy })
  }
  const pushed = resolveAnchored(movedAnchors, field, may) ?? new Map()
  return { anchors: movedAnchors, pushed }
}

/** What `box`, growing from `was` where it is, pushes aside: none if something immovable is strictly overlapped. */
export function pushAside(box: Box, field: Field, may: (name: string) => boolean, was?: Box): Map<string, Box> {
  if (!finiteBox(box)) return new Map()
  return resolveAnchored(new Map([["__anchor__", box]]), field, may, was) ?? new Map()
}

/** Anchored placement: keep `box` where the user put it, gently shrinking only to fit a tight multi-box gap with zero pushes or clear an immovable box. */
function stay(box: Box, field: Field, may: (name: string) => boolean, tall?: (w: number) => number, was?: Box): Fitted | null {
  const [cx, cy] = [box.x + box.w / 2, box.y + box.h / 2]

  // Tight-gap gentle shrink: if squeezed between 2+ boxes and shrinking gently (<= 20%, >= NARROWEST) fits with zero pushes, fit cleanly without shoving!
  if (tall && !was && field.under(around(box, GAP)).size >= 2) {
    for (const [idx, { w, h }] of sizesOf(box, tall, PUSHED_SMALLEST, 0).entries()) {
      if (idx === 0) continue
      const here: Box = { x: Math.round(cx - w / 2), y: Math.round(cy - h / 2), w, h }
      if (!field.under(around(here, GAP)).size) {
        return { ...grown(here, box.w, field, tall), pushed: new Map() }
      }
    }
  }

  // Primary rule: keep `box` strictly at its exact target `(x, y, w, h)` and move pushable neighbors around it.
  const direct = resolveAnchored(new Map([["__anchor__", box]]), field, may, was)
  if (direct !== null) return { ...box, pushed: direct }

  // Blocked by an immovable box: try gentle shrink around center before falling back to moving `box`.
  if (tall && !was) {
    for (const [idx, { w, h }] of sizesOf(box, tall, PUSHED_SMALLEST, 0).entries()) {
      if (idx === 0) continue
      const here: Box = { x: Math.round(cx - w / 2), y: Math.round(cy - h / 2), w, h }
      const pushed = resolveAnchored(new Map([["__anchor__", here]]), field, may, was)
      if (pushed !== null) {
        return { ...(pushed.size ? here : grown(here, box.w, field, tall)), pushed }
      }
    }
  }

  return null
}

/**
 * Simple, deterministic, guaranteed-convergent anchored collision resolver.
 *
 * All boxes in `anchors` stay strictly pinned. Any immovable (`!may`) box in `field` also stays pinned.
 * Returns `null` only if an anchor strictly overlaps an immovable box.
 * Otherwise returns the map of displaced pushable boxes, guaranteed to have:
 * - Zero pairwise overlaps involving any anchor or moved box
 * - Clean `GAP` separation on every resolved pair
 * - Strict finite convergence and exact idempotency (`resolve(resolve(x))` moves nothing)
 */
function resolveAnchored(anchors: Map<string, Box>, field: Field, may: (name: string) => boolean, was?: Box): Map<string, Box> | null {
  // 1. Refuse anchoring if any anchor strictly overlaps an immovable box.
  for (const aBox of anchors.values()) {
    for (const [other] of field.under(aBox)) {
      if (!may(other)) return null
    }
  }

  const anchorList = [...anchors.entries()].sort(([a], [b]) => (a < b ? -1 : 1))
  let acx = 0
  let acy = 0
  for (const [, aBox] of anchorList) {
    acx += aBox.x + aBox.w / 2
    acy += aBox.y + aBox.h / 2
  }
  acx /= anchorList.length
  acy /= anchorList.length

  const moved = new Map<string, Box>()
  const posOf = (name: string): Box => moved.get(name) ?? field.get(name)!

  const anchorSep = (_anchor: Box, orig: Box, way: Way): number => {
    if (!was || anchors.size !== 1) return GAP
    if (overlap(was, orig)) return GAP
    return sepOf(was, orig, way)
  }

  const hitsFixed = (candidate: Box): boolean => {
    for (const [, aBox] of anchorList) if (overlap(candidate, aBox)) return true
    for (const [other] of field.under(candidate)) if (!may(other)) return true
    return false
  }

  const nearMovable = (region: Box, skip?: string): [string, Box][] => {
    const found = new Map<string, Box>()
    for (const [name, box] of field.under(region)) {
      if (name === skip || moved.has(name) || !may(name)) continue
      found.set(name, box)
    }
    for (const [name, box] of moved) {
      if (name === skip) continue
      if (overlap(region, box)) found.set(name, box)
    }
    return [...found.entries()].sort(([a], [b]) => (a < b ? -1 : 1))
  }

  /** Best cardinal placement of `box` to clear `blocker` by `sepFor(way)`, avoiding fixed obstacles. */
  const bestAwayFrom = (blocker: Box, box: Box, orig: Box, sepFor: (w: Way) => number, fromWas?: Box): { box: Box; way: Way } | null => {
    const needs = WAYS.map((w) => short(blocker, box, w, sepFor(w)))
    if (Math.min(...needs) <= 0) return null
    let best: { box: Box; way: Way; score: number } | null = null
    const obx = box.x + box.w / 2 - acx
    const oby = box.y + box.h / 2 - acy
    const oldR2 = obx * obx + oby * oby
    // During live resize (`fromWas`), prefer keeping a box on the side of the growing box it started on so it glides smoothly instead of flipping axes mid-pull.
    const startedClear = fromWas ? WAYS.map((w) => short(fromWas, orig, w, 0) <= 0) : null
    const hasStartedSide = Boolean(startedClear?.some(Boolean))
    for (const way of WAYS) {
      if (needs[way] <= 0) continue
      const cand = placeClear(blocker, box, way, sepFor(way))
      const dist = Math.abs(cand.x - box.x) + Math.abs(cand.y - box.y)
      const origDist = Math.abs(cand.x - orig.x) + Math.abs(cand.y - orig.y)
      const fixedPenalty = hitsFixed(cand) ? 1e9 : 0
      const sidePenalty = hasStartedSide && !startedClear![way] ? 1e6 : 0
      const nbx = cand.x + cand.w / 2 - acx
      const nby = cand.y + cand.h / 2 - acy
      const outward = nbx * nbx + nby * nby >= oldR2 ? 0 : 0.01
      const score = fixedPenalty + sidePenalty + dist + 0.05 * origDist + outward + way * 1e-4
      if (!best || score < best.score) best = { box: cand, way, score }
    }
    return best ? { box: best.box, way: best.way } : null
  }

  // 2. Stage A: Initial directional wave outward from each anchor (preserves clean rows & columns!).
  const initialHits = new Map<string, Box>()
  for (const [, aBox] of anchorList) {
    for (const [name, hit] of field.under(around(aBox, GAP))) {
      if (!may(name)) continue
      const needs = WAYS.map((w) => short(aBox, hit, w, anchorSep(aBox, hit, w)))
      if (Math.min(...needs) > 0) initialHits.set(name, hit)
    }
  }
  if (!initialHits.size) return moved

  const hitOrder = [...initialHits.keys()].sort((a, b) => {
    const ba = initialHits.get(a)!
    const bb = initialHits.get(b)!
    const da = Math.hypot(ba.x + ba.w / 2 - acx, ba.y + ba.h / 2 - acy)
    const db = Math.hypot(bb.x + bb.w / 2 - acx, bb.y + bb.h / 2 - acy)
    return da - db || (a < b ? -1 : 1)
  })

  for (const name of hitOrder) {
    const orig = field.get(name)!
    let cur = posOf(name)
    for (const [, aBox] of anchorList) {
      const pick = bestAwayFrom(aBox, cur, orig, (w) => anchorSep(aBox, orig, w), anchors.size === 1 ? was : undefined)
      if (!pick) continue
      moved.set(name, pick.box)
      cur = pick.box
      // Propagate directional wave along `pick.way` using current positions.
      const queue: string[] = [name]
      for (let steps = 0; queue.length && steps < MAX_WAVE; steps++) {
        const u = queue.shift()!
        const uBox = posOf(u)
        const uOrig = field.get(u)!
        for (const [v, vBox] of nearMovable(around(uBox, GAP), u)) {
          const vOrig = field.get(v)!
          const sep = overlap(uBox, vBox) || overlap(uOrig, vOrig) ? GAP : sepOf(uOrig, vOrig, pick.way)
          const need = short(uBox, vBox, pick.way, sep)
          if (need <= 0) continue
          if (centerAlong(vBox, pick.way) < centerAlong(uBox, pick.way) && centerAlong(vOrig, pick.way) < centerAlong(uOrig, pick.way)) continue
          const nextV = placeClear(uBox, vBox, pick.way, sep)
          if (hitsFixed(nextV)) continue
          moved.set(v, nextV)
          queue.push(v)
        }
      }
    }
  }

  // 3. Stage B: Bounded deterministic relaxation loop (resolves clusters, cross-waves, and multi-anchor pinches).
  for (let iter = 0; iter < MAX_RELAX_ITERS; iter++) {
    let changed = false

    // B1: Enforce anchor separation on every nearby movable box.
    for (const [, aBox] of anchorList) {
      for (const [mName, mBox] of nearMovable(around(aBox, GAP))) {
        const orig = field.get(mName)!
        const pick = bestAwayFrom(aBox, mBox, orig, (w) => anchorSep(aBox, orig, w), anchors.size === 1 ? was : undefined)
        if (pick) {
          moved.set(mName, pick.box)
          changed = true
        }
      }
    }

    // B2: Enforce immovable (`!may`) separation on moved boxes.
    for (const mName of [...moved.keys()].sort()) {
      let mBox = moved.get(mName)!
      const mOrig = field.get(mName)!
      for (const [fName, fBox] of [...field.under(around(mBox, GAP))].sort(([a], [b]) => (a < b ? -1 : 1))) {
        if (may(fName)) continue
        const pick = bestAwayFrom(fBox, mBox, mOrig, (w) => (overlap(mBox, fBox) || overlap(mOrig, fBox) ? GAP : sepOf(mOrig, fBox, w)))
        if (pick) {
          moved.set(mName, pick.box)
          mBox = pick.box
          changed = true
        }
      }
    }

    // B3: Enforce movable-vs-movable separation (directed outward from anchor centroid so boxes never ping-pong).
    for (const aName of [...moved.keys()].sort()) {
      let aBox = moved.get(aName)!
      const aOrig = field.get(aName)!
      for (const [bName, bBox] of nearMovable(around(aBox, GAP), aName)) {
        const bOrig = field.get(bName)!
        const sepFor = (w: Way) => (overlap(aBox, bBox) || overlap(aOrig, bOrig) ? GAP : sepOf(aOrig, bOrig, w))
        const needs = WAYS.map((w) => short(aBox, bBox, w, sepFor(w)))
        if (Math.min(...needs) <= 0) continue

        const bMoved = moved.has(bName)
        const distA = Math.hypot(aBox.x + aBox.w / 2 - acx, aBox.y + aBox.h / 2 - acy)
        const distB = Math.hypot(bBox.x + bBox.w / 2 - acx, bBox.y + bBox.h / 2 - acy)
        // Prefer pushing unmoved neighbor `b`, else push whichever box is further from the anchor centroid (tie-break: later name).
        const pushBFirst = !bMoved || distB > distA + 1 || (Math.abs(distB - distA) <= 1 && aName < bName)

        let best: { target: "a" | "b"; box: Box; score: number } | null = null
        for (const way of WAYS) {
          if (needs[way] <= 0) continue
          const candB = placeClear(aBox, bBox, way, sepFor(way))
          const scoreB =
            (hitsFixed(candB) ? 1e9 : 0) +
            (Math.abs(candB.x - bBox.x) + Math.abs(candB.y - bBox.y)) +
            (pushBFirst ? 0 : 0.5) +
            way * 1e-4
          if (!best || scoreB < best.score) best = { target: "b", box: candB, score: scoreB }

          const opp = OPPOSITE[way]
          const candA = placeClear(bBox, aBox, opp, sepFor(way))
          const scoreA =
            (hitsFixed(candA) ? 1e9 : 0) +
            (Math.abs(candA.x - aBox.x) + Math.abs(candA.y - aBox.y)) +
            (pushBFirst ? 0.5 : 0) +
            opp * 1e-4
          if (!best || scoreA < best.score) best = { target: "a", box: candA, score: scoreA }
        }
        if (best) {
          if (best.target === "b") {
            moved.set(bName, best.box)
          } else {
            moved.set(aName, best.box)
            aBox = best.box
          }
          changed = true
        }
      }
    }

    if (!changed) break
  }

  // 4. Stage C: Deterministic escape safety net — guarantees 0 residual overlaps even in pathological box canyons.
  const remaining = new Set<string>()
  for (const [, aBox] of anchorList) {
    for (const [name, box] of nearMovable(around(aBox, GAP))) {
      const orig = field.get(name)!
      const needs = WAYS.map((w) => short(aBox, box, w, anchorSep(aBox, orig, w)))
      if (Math.min(...needs) > 0) remaining.add(name)
    }
  }
  for (const [mName, mBox] of moved) {
    if (hitsFixed(mBox)) {
      remaining.add(mName)
      continue
    }
    for (const [other, otherBox] of nearMovable(mBox, mName)) {
      if (overlap(mBox, otherBox)) {
        remaining.add(mName)
        if (moved.has(other)) remaining.add(other)
      }
    }
  }
  if (remaining.size) {
    const temp = new Field()
    for (const [aName, aBox] of anchorList) temp.add(`__a:${aName}`, aBox)
    for (const [name, box] of field.entries()) {
      if (remaining.has(name)) continue
      temp.add(name, moved.get(name) ?? box)
    }
    for (const name of [...remaining].sort()) {
      const orig = field.get(name)!
      const placed = findNearestClear(orig, temp)
      const clean: Box = { x: Math.round(placed.x), y: Math.round(placed.y), w: orig.w, h: orig.h }
      moved.set(name, clean)
      temp.add(name, clean)
    }
  }

  // 5. Prune entries that ended up back at their original coordinates.
  for (const [name, at] of [...moved]) {
    const orig = field.get(name)
    if (orig && at.x === orig.x && at.y === orig.y && at.w === orig.w && at.h === orig.h) moved.delete(name)
  }

  return moved
}

/** Find the minimal integer translation `(dx, dy)` moving all `anchors` clear of every box in `obstacles`. */
function findGroupClearShift(anchors: Map<string, Box>, obstacles: Field): { dx: number; dy: number } {
  const list = [...anchors.values()]
  const hitsAt = (dx: number, dy: number): { a: Box; hit: Box }[] => {
    const out: { a: Box; hit: Box }[] = []
    for (const a of list) {
      const shifted: Box = { x: a.x + dx, y: a.y + dy, w: a.w, h: a.h }
      for (const hit of obstacles.under(around(shifted, GAP)).values()) out.push({ a: shifted, hit })
    }
    return out
  }
  const heap = new Heap()
  const seen = new Set<string>()
  const push = (dx: number, dy: number) => {
    const key = `${dx}:${dy}`
    if (seen.has(key)) return
    seen.add(key)
    heap.push({ cost: Math.hypot(dx, dy), x: dx, y: dy, size: 0 })
  }
  push(0, 0)
  for (let looks = 0; looks < LOOKS; looks++) {
    const at = heap.pop()
    if (!at) break
    const hits = hitsAt(at.x, at.y)
    if (!hits.length) return { dx: at.x, dy: at.y }
    for (const { a, hit } of hits) {
      push(at.x + Math.floor(hit.x - a.w - GAP - a.x), at.y)
      push(at.x + Math.ceil(hit.x + hit.w + GAP - a.x), at.y)
      push(at.x, at.y + Math.floor(hit.y - a.h - GAP - a.y))
      push(at.x, at.y + Math.ceil(hit.y + hit.h + GAP - a.y))
    }
  }
  // Fallback: shift entire group bounding box outside `obstacles`.
  const left = Math.min(...list.map((b) => b.x))
  const top = Math.min(...list.map((b) => b.y))
  const right = Math.max(...list.map((b) => b.x + b.w))
  const bottom = Math.max(...list.map((b) => b.y + b.h))
  const bound: Box = { x: left, y: top, w: right - left, h: bottom - top }
  const out = obstacles.beside(bound)
  return { dx: Math.round(out.x - bound.x), dy: Math.round(out.y - bound.y) }
}

/** Cheapest mix of moving (by center) and optionally shrinking `box` to sit GAP clear of `field`. */
function findNearestClear(box: Box, field: Field, tall?: (w: number) => number): Fitted {
  const scale = (box.w + box.h) / 2 || 1
  const [cx, cy] = [box.x + box.w / 2, box.y + box.h / 2]
  const sizes = sizesOf(box, tall, SMALLEST, SHRINK_AT_ALL)
  const heap = new Heap()
  const seen = new Set<string>()
  const look = (x: number, y: number, size: number) => {
    const rx = Math.round(x)
    const ry = Math.round(y)
    const key = `${size}:${rx}:${ry}`
    if (seen.has(key)) return
    seen.add(key)
    const { w, h, cost } = sizes[size]
    heap.push({ cost: Math.hypot(rx + w / 2 - cx, ry + h / 2 - cy) / scale + cost, x: rx, y: ry, size })
  }
  sizes.forEach(({ w, h }, size) => look(cx - w / 2, cy - h / 2, size))
  for (let looks = 0; looks < LOOKS; looks++) {
    const at = heap.pop()
    if (!at) break
    const { w, h, cost } = sizes[at.size]
    const here = { x: at.x, y: at.y, w, h }
    const hits = field.under(around(here, GAP))
    if (!hits.size) return { ...grown(here, box.w, field, tall), pushed: new Map() }
    if (at.size && at.cost - cost > SHRUNK_NEAR) continue
    for (const hit of hits.values()) {
      look(Math.floor(hit.x - w - GAP), at.y, at.size)
      look(Math.ceil(hit.x + hit.w + GAP), at.y, at.size)
      look(at.x, Math.floor(hit.y - h - GAP), at.size)
      look(at.x, Math.ceil(hit.y + hit.h + GAP), at.size)
    }
  }
  return { ...field.beside(box), pushed: new Map(), beside: true }
}

/** Its own size, then each step smaller it may take down to `smallest` of it, with what that costs. */
function sizesOf(box: Box, tall: ((w: number) => number) | undefined, smallest: number, atAll: number): Size[] {
  const sizes = [{ w: box.w, h: box.h, cost: 0 }]
  const least = Math.max(box.w * smallest, NARROWEST)
  if (!tall || least >= box.w || tall(least) >= box.h) return sizes
  for (let step = 1; box.w * (1 - step * STEP) >= least - 0.5; step++) {
    const w = Math.max(NARROWEST, Math.round(box.w * (1 - step * STEP)))
    if (w >= sizes[sizes.length - 1].w) continue
    const h = tall(w)
    if (!Number.isFinite(h) || h <= 0) continue
    sizes.push({ w, h, cost: atAll + 1 - w / box.w })
  }
  return sizes
}

/** Shrunk to fit, it grows back about its centre as far as it stays clear by a gap, up to its own width. */
function grown(box: Box, most: number, field: Field, tall?: (w: number) => number): Box {
  if (!tall || !Number.isFinite(most) || box.w >= most) return box
  const [cx, cy] = [box.x + box.w / 2, box.y + box.h / 2]
  const at = (w: number): Box => {
    const h = tall(w)
    return { x: Math.round(cx - w / 2), y: Math.round(cy - h / 2), w, h }
  }
  const clear = (w: number) => {
    const candidate = at(w)
    return Number.isFinite(candidate.h) && candidate.h > 0 && !field.under(around(candidate, GAP)).size
  }
  let [fits, not] = [Math.floor(box.w), Math.floor(most) + 1]
  while (not - fits > 1) {
    const mid = Math.floor((fits + not) / 2)
    if (clear(mid)) fits = mid
    else not = mid
  }
  return at(fits)
}

/** The cheapest look first; ties go to the larger size, then the same place every time. */
class Heap {
  private looks: Look[] = []

  private static before(a: Look, b: Look) {
    return a.cost - b.cost || a.size - b.size || a.y - b.y || a.x - b.x
  }

  push(look: Look) {
    const { looks } = this
    looks.push(look)
    for (let at = looks.length - 1; at > 0; ) {
      const up = (at - 1) >> 1
      if (Heap.before(looks[up], looks[at]) <= 0) break
      ;[looks[up], looks[at]] = [looks[at], looks[up]]
      at = up
    }
  }

  pop(): Look | undefined {
    const { looks } = this
    const top = looks[0]
    const last = looks.pop()
    if (!looks.length || !last) return top
    looks[0] = last
    for (let at = 0; ; ) {
      const [left, right] = [2 * at + 1, 2 * at + 2]
      let least = at
      if (left < looks.length && Heap.before(looks[left], looks[least]) < 0) least = left
      if (right < looks.length && Heap.before(looks[right], looks[least]) < 0) least = right
      if (least === at) break
      ;[looks[least], looks[at]] = [looks[at], looks[least]]
      at = least
    }
    return top
  }
}

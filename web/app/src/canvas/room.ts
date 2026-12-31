import type { Box } from "./graph"

/** Never less than this is taken for what can be seen, however wide a drawer lies over it. */
const LEAST = 320

const boxOf = (selector: string) => {
  const at = document.querySelector(selector)?.getBoundingClientRect()
  return at?.width ? at : undefined
}

/** The part of the window that's the canvas's own: beside what always floats over its edges, the open chat at the left, the bar for adding boxes at the
 *  right and the bar at the top. An open drawer isn't counted, as it comes and goes: a view fitted beside it would be another one without it. */
export const room = () => {
  // On a narrow page there's no canvas beside the chat.
  const left = innerWidth < 760 ? 0 : (boxOf(".assistant[data-open]")?.right ?? 0)
  return { left, top: boxOf(".top")?.bottom ?? 0, right: Math.max(left + LEAST, innerWidth - (boxOf(".tools")?.width ?? -8) - 8) }
}

/** What of it can be seen now, clear of an open drawer: where something new is put, and what a zoom goes about. */
export const seen = () => {
  const own = room()
  const drawer = boxOf(".drawer")
  return drawer ? { ...own, right: Math.max(own.left + LEAST, Math.min(own.right, boxOf(".tools")?.left ?? drawer.left, drawer.left)) } : own
}

const GAP = 24

/** How far to the right the boxes `on` the screen go so that none is under `card`: as little as does. Where a crowd reaches past it to the left,
 *  so that nothing does, as far as the card is wide: what was seen there stands beside it then. */
export function asideOf(on: readonly Box[], card: Box): number {
  const level = on.filter((box) => box.y < card.y + card.h + GAP && box.y + box.h > card.y)
  const most = card.x + card.w + GAP
  const under = (by: number) => level.filter((box) => box.x + by < most && box.x + box.w + by > card.x)
  let by = 0
  for (let held = under(by); held.length; held = under(by)) {
    by = most - Math.min(...held.map((box) => box.x))
    if (by > most) return most
  }
  return by
}

/** The part of the window where the canvas can be seen, clear of what floats over its edges: the bar for adding boxes and an open drawer at the
 *  right, the bar at the top. What stands at an edge is measured here and nowhere else. */
export const room = () => {
  const edge = (selector: string) => {
    const at = document.querySelector(selector)?.getBoundingClientRect()
    return at?.width ? at : undefined
  }
  return {
    left: 0,
    top: edge(".top")?.bottom ?? 0,
    right: Math.min(innerWidth, edge(".tools")?.left ?? innerWidth, edge(".drawer")?.left ?? innerWidth),
  }
}

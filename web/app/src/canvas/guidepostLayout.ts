import type { Guidepost } from "../api/calcifer"
import type { Box } from "./graph"

export type Guideposts = Record<string, Guidepost>
const GAP = 16
export const FREE = "@guidepost/"
export const sizeOfPost = (post: Guidepost) => post.expanded ? { w: 252, h: 162 } : { w: 132, h: 36 }
export const freeBox = (post: Guidepost): Box => ({ x: post.x, y: post.y, ...sizeOfPost(post) })

/** Stable order in every window, even when two posts latch during the same project read. */
const groups = new WeakMap<Guideposts, Map<string, string[]>>()
const empty: string[] = []
export function latched(posts: Guideposts, name: string) {
  let byName = groups.get(posts)
  if (!byName) {
    byName = new Map<string, string[]>()
    for (const id of Object.keys(posts).sort()) {
      const name = posts[id].host
      if (name) {
        if (!byName.has(name)) byName.set(name, [])
        byName.get(name)!.push(id)
      }
    }
    groups.set(posts, byName)
  }
  return byName.get(name) ?? empty
}

export function postBox(posts: Guideposts, id: string, body?: Box): Box {
  const post = posts[id]
  if (!post.host || !body) return freeBox(post)
  let y = body.y
  for (const other of latched(posts, post.host)) {
    if (other === id) break
    y += sizeOfPost(posts[other]).h + GAP
  }
  return { x: body.x + body.w + GAP, y, ...sizeOfPost(post) }
}

/** Include the attached column only for placement. The image, resize grips and stored card keep their own dimensions. */
export function occupied(posts: Guideposts, name: string, body: Box): Box {
  let width = 0, height = 0
  for (const id of latched(posts, name)) {
    const size = sizeOfPost(posts[id])
    width = Math.max(width, size.w + GAP)
    height += size.h + (height ? GAP : 0)
  }
  return width ? { ...body, w: body.w + width, h: Math.max(body.h, height) } : body
}

export function withoutPosts(posts: Guideposts, name: string, box: Box): Box {
  const extra = occupied(posts, name, { ...box, w: 0 }).w
  return extra ? { ...box, w: box.w - extra } : box
}

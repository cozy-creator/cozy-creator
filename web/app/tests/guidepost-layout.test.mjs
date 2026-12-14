import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import { stripTypeScriptTypes } from "node:module"
import test from "node:test"

const path = new URL("../src/canvas/guidepostLayout.ts", import.meta.url)
const layout = await import("data:text/javascript;base64," + Buffer.from(stripTypeScriptTypes(readFileSync(path, "utf8"))).toString("base64"))
const body = { x: -80, y: 5, w: 320, h: 190 }
const pinned = { host: "actor", text: "Notes for the next pass", expanded: true, x: 40, y: 80 }

test("guidepost placement leaves the displayed picture unchanged", () => {
  const posts = { first: pinned }
  const box = layout.postBox(posts, "first", body)
  assert.ok(box.x > body.x + body.w)
  assert.equal(box.y, body.y)
  assert.equal(layout.occupied(posts, "actor", body).w, box.x + box.w - body.x)
  assert.deepEqual(layout.withoutPosts(posts, "actor", layout.occupied(posts, "actor", body)), body)
  assert.equal(layout.occupied(posts, "other", body), body)
  const moved = layout.postBox(posts, "first", { ...body, x: 10, y: -60 })
  assert.deepEqual(moved, { ...box, x: box.x + 90, y: box.y - 65 })
})

test("stacks use stable ordering across clients and collapse frees space", () => {
  const collapsed = { ...pinned, expanded: false }
  const a = { second: collapsed, first: pinned }, b = { first: pinned, second: collapsed }
  for (const key of Object.keys(a)) assert.deepEqual(layout.postBox(a, key, body), layout.postBox(b, key, body))
  const bottom = layout.postBox(a, "second", body)
  assert.ok(bottom.y > body.y + layout.postBox(a, "first", body).h)
  const area = layout.occupied(a, "actor", body)
  assert.ok(area.y + area.h >= bottom.y + bottom.h)
  const smaller = layout.occupied({ first: collapsed }, "actor", body)
  assert.ok(smaller.w < area.w)
  assert.equal(smaller.h, body.h)
})

test("an independent post keeps its own coordinates even beside a moving node", () => {
  const post = { ...pinned, host: undefined }
  assert.deepEqual(layout.postBox({ free: post }, "free", body), layout.freeBox(post))
  assert.equal(layout.occupied({ free: post }, "actor", body), body)
})

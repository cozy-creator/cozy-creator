import assert from "node:assert/strict"
import { it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

const storage = () => {
  const kept = new Map()
  return { getItem: (key) => kept.get(key) ?? null, setItem: (key, value) => kept.set(key, value), removeItem: (key) => kept.delete(key), kept }
}
globalThis.window = globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
Object.defineProperty(globalThis, "localStorage", { value: storage(), configurable: true })
Object.defineProperty(globalThis, "sessionStorage", { value: storage(), configurable: true })

it("draft takes reach the browser's storage only for a project checked as unencrypted", async () => {
  const root = fileURLToPath(new URL("..", import.meta.url))
  const vite = await createServer({ root, configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  try {
    const { CanvasStore } = await vite.ssrLoadModule("/src/canvas/CanvasStore.ts")
    const { saveProjectDraftTakes } = await vite.ssrLoadModule("/src/canvas/draftTakes.ts")
    const { protectProjectView } = await vite.ssrLoadModule("/src/app/view.ts")
    const drafts = { hero: { nextNumber: 3, activeDraftId: "d", drafts: [{ id: "d", number: 2, tool: "a/paint", fields: { prompt: "a secret" }, createdAt: 1 }] } }
    const kept = () => [...localStorage.kept.values()].filter((value) => value.includes("a secret")).length
    /** The project opened with the drafts stored for it. */
    const open = (project) => {
      localStorage.kept.clear()
      saveProjectDraftTakes(project, drafts)
      const store = new CanvasStore({}, {}, project)
      assert.deepEqual(store.persistedDraftTakes, drafts)
      return store
    }
    const change = (store) => { store.schedulePersistDraftTakes(); store.flush() }

    const unknown = open("unknown")
    localStorage.kept.clear()
    change(unknown)
    assert.equal(kept(), 0)

    protectProjectView("plain", false)
    const plain = open("plain")
    localStorage.kept.clear()
    change(plain)
    assert.equal(kept(), 1)
    assert.equal(plain.evictable, true)

    // Encrypted while it's open: what's stored goes, the page keeps it, and nothing stores it again.
    protectProjectView("plain", true)
    plain.storeDraftTakes()
    assert.equal(kept(), 0)
    assert.deepEqual(plain.persistedDraftTakes, drafts)
    assert.equal(plain.evictable, false)
    change(plain)
    plain.schedulePersistDraftTakes()
    plain.retire()
    assert.equal(kept(), 0)

    // Encrypted before it's opened: read into the page first, then gone from the storage.
    protectProjectView("encrypted", true)
    open("encrypted")
    assert.equal(kept(), 0)
  } finally {
    await vite.close()
  }
})

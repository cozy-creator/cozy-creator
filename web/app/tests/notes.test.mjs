import assert from "node:assert/strict"
import test from "node:test"
import { loadTs } from "./_ts_loader.mjs"

const mod = await loadTs("ui/notes.ts")

test.afterEach(() => {
  mod.clearHistory()
  mod.close()
})

test("say() tracks unviewed IDs and keeps unread synchronized", () => {
  const id1 = mod.say("First notice")
  const id2 = mod.say("Second notice")

  assert.equal(mod.unread.get(), 2)
  assert.equal(mod.unviewed.get().size, 2)
  assert.equal(mod.isUnviewed(id1), true)
  assert.equal(mod.isUnviewed(id2), true)
  assert.equal(mod.past.get().length, 2)
  assert.equal(mod.notes.get().length, 2)
})

test("openHistory() preserves unviewed notifications and unread badge count", () => {
  const id1 = mod.say("Render finished")
  const id2 = mod.say("Model downloaded")

  mod.openHistory()
  assert.deepEqual(mod.opened.get(), { history: true })
  assert.equal(mod.unread.get(), 2)
  assert.equal(mod.isUnviewed(id1), true)
  assert.equal(mod.isUnviewed(id2), true)

  // A notification arriving while history is open also starts unviewed.
  const id3 = mod.say("Another update")
  assert.equal(mod.unread.get(), 3)
  assert.equal(mod.isUnviewed(id3), true)
})

test("openNote() marks only the opened notification viewed", () => {
  const id1 = mod.say("First")
  const id2 = mod.say("Second")
  const id3 = mod.say("Third")

  mod.openHistory()
  mod.openNote(id2, true)

  assert.deepEqual(mod.opened.get(), { note: id2, back: true })
  assert.equal(mod.isUnviewed(id1), true)
  assert.equal(mod.isUnviewed(id2), false)
  assert.equal(mod.isUnviewed(id3), true)
  assert.equal(mod.unread.get(), 2)
  assert.equal(mod.unviewed.get().size, 2)

  // Re-opening the same note is idempotent.
  mod.openNote(id2, true)
  assert.equal(mod.unread.get(), 2)
})

test("dismiss() keeps auto-expired notes unviewed and marks explicit user dismiss viewed", () => {
  const autoExpired = mod.say("Faded while away")
  const userDismissed = mod.say("Dismissed explicitly")

  // Auto-expire path calls dismiss(id) without viewed: true.
  mod.dismiss(autoExpired)
  assert.equal(mod.notes.get().some((n) => n.id === autoExpired), false)
  assert.equal(mod.past.get().some((n) => n.id === autoExpired), true)
  assert.equal(mod.isUnviewed(autoExpired), true)
  assert.equal(mod.unread.get(), 2)

  // User clicking Dismiss or action button passes viewed: true.
  mod.dismiss(userDismissed, { viewed: true })
  assert.equal(mod.notes.get().some((n) => n.id === userDismissed), false)
  assert.equal(mod.past.get().some((n) => n.id === userDismissed), true)
  assert.equal(mod.isUnviewed(userDismissed), false)
  assert.equal(mod.unread.get(), 1)
})

test("markViewed() and markAllViewed() clear individual and all unviewed states", () => {
  const id1 = mod.say("One")
  const id2 = mod.say("Two")
  const id3 = mod.say("Three")

  mod.markViewed(id1)
  assert.equal(mod.isUnviewed(id1), false)
  assert.equal(mod.isUnviewed(id2), true)
  assert.equal(mod.isUnviewed(id3), true)
  assert.equal(mod.unread.get(), 2)

  // Unknown / already-viewed IDs are no-ops.
  mod.markViewed(id1)
  mod.markViewed(999999)
  assert.equal(mod.unread.get(), 2)

  mod.markAllViewed()
  assert.equal(mod.unread.get(), 0)
  assert.equal(mod.unviewed.get().size, 0)
  assert.equal(mod.isUnviewed(id2), false)
  assert.equal(mod.isUnviewed(id3), false)
})

test("removePast() removes from past, live notes, and unviewed, and closes opened note if matching", () => {
  const id1 = mod.say("Keep me")
  const id2 = mod.say("Remove me")
  const id3 = mod.say("Also keep")

  // Remove while still unviewed and live.
  mod.removePast(id2)
  assert.equal(mod.past.get().some((n) => n.id === id2), false)
  assert.equal(mod.notes.get().some((n) => n.id === id2), false)
  assert.equal(mod.isUnviewed(id2), false)
  assert.equal(mod.unread.get(), 2)

  // Removing a note that is currently open closes the opened dialog.
  mod.openNote(id1, true)
  assert.deepEqual(mod.opened.get(), { note: id1, back: true })
  assert.equal(mod.unread.get(), 1)
  mod.removePast(id1)
  assert.equal(mod.opened.get(), null)
  assert.equal(mod.past.get().map((n) => n.id).join(","), String(id3))

  // Removing a note while history is open keeps history open.
  mod.openHistory()
  mod.removePast(id3)
  assert.deepEqual(mod.opened.get(), { history: true })
  assert.equal(mod.past.get().length, 0)
  assert.equal(mod.unread.get(), 0)
})

test("clearHistory() clears past, live notes, and unviewed while preserving history panel state", () => {
  const id1 = mod.say("A")
  mod.say("B")

  // If a single note dialog is open, clearHistory closes it.
  mod.openNote(id1, true)
  mod.clearHistory()
  assert.equal(mod.past.get().length, 0)
  assert.equal(mod.notes.get().length, 0)
  assert.equal(mod.unread.get(), 0)
  assert.equal(mod.unviewed.get().size, 0)
  assert.equal(mod.opened.get(), null)

  // If history is open, clearHistory leaves history open showing empty state.
  mod.say("C")
  mod.openHistory()
  mod.clearHistory()
  assert.deepEqual(mod.opened.get(), { history: true })
  assert.equal(mod.past.get().length, 0)
  assert.equal(mod.unread.get(), 0)
})

test("pruning past beyond KEPT evicts old IDs from unviewed so unread never exceeds KEPT", () => {
  const firstIds = []
  for (let i = 0; i < mod.KEPT + 15; i++) {
    const id = mod.say(`Message ${i}`)
    if (i < 15) firstIds.push(id)
  }

  assert.equal(mod.past.get().length, mod.KEPT)
  assert.equal(mod.unread.get(), mod.KEPT)
  assert.equal(mod.unviewed.get().size, mod.KEPT)
  for (const evicted of firstIds) {
    assert.equal(mod.isUnviewed(evicted), false)
    assert.equal(mod.past.get().some((n) => n.id === evicted), false)
  }
})

test("hasMore() allows error notes with copy text to expand for copying", () => {
  const plainId = mod.say("Plain info")
  const errorId = mod.say("Failed to save", new Error("disk full"))
  const plain = mod.past.get().find((n) => n.id === plainId)
  const err = mod.past.get().find((n) => n.id === errorId)

  assert.equal(mod.hasMore(plain), false)
  assert.equal(mod.hasMore(err), true)
  assert.ok(err.copy)
})

test("evicting live toasts beyond 8 cleans up held state while keeping them in past and unviewed", () => {
  const firstId = mod.say("Burst 0")
  mod.held.add(firstId)
  for (let i = 1; i <= 9; i++) {
    mod.say(`Burst ${i}`)
  }

  assert.equal(mod.notes.get().length, 8)
  assert.equal(mod.notes.get().some((n) => n.id === firstId), false)
  assert.equal(mod.held.has(firstId), false)
  assert.equal(mod.past.get().some((n) => n.id === firstId), true)
  assert.equal(mod.isUnviewed(firstId), true)
  assert.equal(mod.unread.get(), 10)
})

import assert from "node:assert/strict"
import { existsSync } from "node:fs"
import { registerHooks } from "node:module"
import { dirname, resolve } from "node:path"
import { describe, it } from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"
import ts from "typescript"

registerHooks({
  resolve(specifier, context, nextResolve) {
    const path = specifier.startsWith(".") && resolve(dirname(fileURLToPath(context.parentURL)), `${specifier}.ts`)
    return path && existsSync(path) ? { url: pathToFileURL(path).href, shortCircuit: true } : nextResolve(specifier, context)
  },
  load(url, context, nextLoad) {
    if (!url.endsWith(".ts")) return nextLoad(url, context)
    const { source } = nextLoad(url, { ...context, format: "module-typescript" })
    return {
      format: "module",
      source: ts.transpileModule(String(source), {
        compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
      }).outputText,
    }
  },
})

globalThis.document ??= { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }

const { PageHistory, SCOPE_CANVAS } = await import("../src/canvas/history.ts")

const settle = () => new Promise((done) => setImmediate(done))

const entry = (id, words, scope, extra = {}) => ({
  id,
  at_ms: 1000,
  by: { via: "page", client: "tab-1" },
  words,
  scope,
  ...extra,
})

describe("PageHistory scoped undo/redo (cl-1842)", () => {
  it("keeps canvas and per-node redo stacks independent and race-free across rapid focus switches", async () => {
    const requests = []
    const resolvers = new Map()
    const client = {
      history(id, limit, scope) {
        requests.push({ id, limit, scope })
        const p = Promise.withResolvers()
        resolvers.set(scope, p)
        return p.promise
      },
    }
    const history = new PageHistory(client, () => "proj-1", () => new Set())

    // Start on canvas free-roam.
    assert.equal(history.scope, SCOPE_CANVAS)
    history.read()
    // Rapidly switch focus to node:a and then node:b before canvas response resolves.
    history.setScope("node:a")
    history.setScope("node:b")
    assert.deepEqual(
      requests.map((r) => r.scope),
      [SCOPE_CANVAS, "node:a", "node:b"],
    )

    // Resolve out-of-order: node:b first, then canvas, then node:a.
    resolvers.get("node:b").resolve({
      entries: [entry("b1", "Set prompt on B", "node:b")],
      undo: "b1",
    })
    resolvers.get(SCOPE_CANVAS).resolve({
      entries: [entry("c1", "Moved A", SCOPE_CANVAS)],
      undo: "c1",
    })
    resolvers.get("node:a").resolve({
      entries: [entry("a1", "Set prompt on A", "node:a")],
      undo: "a1",
    })
    await settle()

    // Active scope is still node:b; stale canvas/node:a responses must not clobber entries.
    assert.equal(history.scope, "node:b")
    assert.deepEqual(history.entries.get().map((e) => e.id), ["b1"])
    assert.equal(history.nextUndo()?.target.entry, "b1")
    assert.equal(history.nextUndo()?.target.scope, "node:b")

    // Undo on canvas, then make a new edit inside node:a — canvas redo must stay alive!
    history.setScope(SCOPE_CANVAS)
    assert.equal(history.nextUndo(SCOPE_CANVAS)?.target.entry, "c1")
    history.mark({ entry: "c1", scope: SCOPE_CANVAS }, true)
    assert.equal(history.nextRedo(SCOPE_CANVAS)?.target.entry, "c1")

    history.setScope("node:a")
    history.did({ edit: "edit-a2", scope: "node:a", words: "Set seed on A", before: [] })
    assert.equal(history.nextUndo("node:a")?.target.edit, "edit-a2")
    assert.equal(history.nextRedo(SCOPE_CANVAS)?.target.entry, "c1", "node:a edit must never clear canvas Redo")

    // Undo in node:a, then edit in node:b — node:a Redo must stay alive!
    history.mark({ edit: "edit-a2", scope: "node:a" }, true)
    assert.equal(history.nextRedo("node:a")?.target.edit, "edit-a2")
    history.did({ edit: "edit-b2", scope: "node:b", words: "Set seed on B", before: [] })
    assert.equal(history.nextRedo("node:a")?.target.edit, "edit-a2", "node:b edit must never clear node:a Redo")
    assert.equal(history.nextUndo("node:b")?.target.edit, "edit-b2")
  })

  it("upgrades provisional node_name scopes to canonical node:<box_id> without losing steps or redos", async () => {
    const fetched = []
    const client = {
      history: async (_id, _limit, scope) => {
        fetched.push(scope)
        return { entries: [] }
      },
    }
    const history = new PageHistory(client, () => "proj-1", () => new Set())
    history.setScope("node_name:shot")
    history.did({ edit: "e1", scope: "node_name:shot", nodeId: "n1", words: "Set prompt on shot", before: [] })
    history.mark({ edit: "e1", scope: "node_name:shot" }, true)
    assert.equal(history.nextRedo("node_name:shot")?.target.edit, "e1")

    history.rekeyScope("node_name:shot", "node:box-42", "n1")
    await settle()
    assert.equal(history.scope, "node:box-42")
    assert.equal(history.nextRedo("node:box-42")?.target.edit, "e1")
    assert.equal(history.nextRedo("node:box-42")?.target.scope, "node:box-42")
    assert.ok(fetched.includes("node:box-42"))
  })

  it("keeps a step that Calcifer files with another box, whatever it lists of this one", async () => {
    let listed = { entries: [] }
    const history = new PageHistory({ history: async () => listed }, () => "proj-1", () => new Set())
    history.setScope("node:film")
    await settle()
    const did = (edit, words, apart) => history.did({ edit, words, scope: "node:film", apart, before: [] })
    const read = async (...entries) => { listed = { entries, undo: entries[0]?.id }; history.read(); await settle() }
    // A shot is pulled on its film: its own box's history has it.
    did("pull", "Made Shot_1 13 s long", true)
    await read()
    did("move", "Moved a clip")
    await read(entry("m", "Moved a clip", "node:film", { edits: ["move"] }))
    // One that changes the film and the shot is the film's until its second write, and nobody's box's then.
    did("both", "Made Shot_1 8 s long", true)
    await read(entry("b", "Set timeline", "node:film", { edits: ["both"], at_ms: 2000 }), entry("m", "Moved a clip", "node:film", { edits: ["move"] }))
    await read(entry("m", "Moved a clip", "node:film", { edits: ["move"] }))
    const back = []
    for (let next = history.nextUndo(); next; next = history.nextUndo()) {
      back.push(next.words)
      history.mark(next.target, true)
    }
    assert.deepEqual(back, ["Made Shot_1 8 s long", "Moved a clip", "Made Shot_1 13 s long"])
  })

  it("takes back what the assistant did since before a pull that's filed with its shot", async () => {
    let listed = { entries: [entry("old", "Added two clips", "node:film", { by: { via: "chat" } })], undo: "old" }
    const history = new PageHistory({ history: async () => listed }, () => "proj-1", () => new Set())
    history.setScope("node:film")
    await settle()
    history.did({ edit: "pull", words: "Made Shot_1 13 s long", scope: "node:film", apart: true, before: [] })
    assert.equal(history.nextUndo()?.words, "Made Shot_1 13 s long", "an older one stays behind it")
    listed = { entries: [entry("new", "Planned the film", "node:film", { by: { via: "chat" }, at_ms: 2000 }), ...listed.entries], undo: "new" }
    history.read()
    await settle()
    const back = []
    for (let next = history.nextUndo(); next; next = history.nextUndo()) {
      back.push(next.words)
      history.mark(next.target, true)
    }
    assert.deepEqual(back, ["Planned the film", "Made Shot_1 13 s long", "Added two clips"])
  })

  it("keeps cross-scope chat entries reachable via entryOf while focused on a chat node", async () => {
    const client = {
      history: async (_id, _limit, scope) => ({
        entries:
          scope === SCOPE_CANVAS
            ? [entry("chat-op", "Changed shot_2", SCOPE_CANVAS, { by: { via: "chat", client: "chat" }, edits: ["chat:q1"] })]
            : [],
      }),
    }
    const history = new PageHistory(client, () => "proj-1", () => new Set())
    history.setScope("node:chat-id")
    await settle()
    history.onEvent(
      entry("chat-op", "Changed shot_2", SCOPE_CANVAS, { by: { via: "chat", client: "chat" }, edits: ["chat:q1"] }),
      null,
    )
    await settle()
    const made = history.entryOf("chat:q1")
    assert.deepEqual(made, { words: "Changed shot_2", undone: false, except: [] })
    // Active chat node's own Undo must still NOT pick up the canvas-scoped chat entry.
    assert.equal(history.nextUndo("node:chat-id"), undefined)
  })

  it("hydrates single-node cross-scope chat entries after reload without touching active scope state", async () => {
    const calls = []
    const client = {
      history: async (_id, _limit, scope) => {
        calls.push(scope ?? null)
        if (!scope) {
          return {
            entries: [
              entry("chat-single", "Set prompt on shot_1", "node:shot-1", {
                by: { via: "chat", client: "director" },
                edits: ["chat:reload-q1"],
              }),
            ],
            undo: "chat-single",
          }
        }
        return { entries: [] }
      },
    }
    const history = new PageHistory(client, () => "proj-1", () => new Set())
    history.setScope("node:chat-id")
    await settle()
    assert.equal(history.entryOf("chat:reload-q1"), undefined)

    // ChatWork requests hydration for the unseen chat edit after page reload.
    history.ensureObserved("chat:reload-q1")
    history.ensureObserved("chat:reload-q1")
    await settle()

    assert.deepEqual(calls, ["node:chat-id", null], "deduplicated unscoped hydration fetches once")
    assert.deepEqual(history.entryOf("chat:reload-q1"), {
      words: "Set prompt on shot_1",
      undone: false,
      except: [],
    })
    assert.equal(history.scopeOf({ edit: "chat:reload-q1" }), "node:shot-1")
    assert.equal(history.nextUndo("node:chat-id"), undefined, "hydrating observed entries must not pollute chat node Undo")
    assert.deepEqual(history.entries.get(), [])
  })
})

describe("What was deleted for good (cl-1860)", () => {
  const added = entry("e2", "Added lamp", SCOPE_CANVAS, { edits: ["back"], undone: { at_ms: 3000, by: { via: "page" } }, at_ms: 2000 })
  const removed = entry("e1", "Deleted lamp", SCOPE_CANVAS, { edits: ["gone"], at_ms: 1500 })
  /** A page that deleted the lamp, brought it back and undid that, and reads `now` after. */
  const after = async (now) => {
    const served = [{ entries: [added, removed], undo: "e1", redo: "e2" }, { entries: now }]
    const history = new PageHistory({ history: async () => served.shift() }, () => "proj-1", () => new Set())
    history.did({ edit: "gone", scope: SCOPE_CANVAS, words: "Deleted lamp", before: [] })
    history.did({ edit: "back", scope: SCOPE_CANVAS, words: "Added lamp", before: [] })
    history.mark({ edit: "back", scope: SCOPE_CANVAS }, true)
    history.read()
    await settle()
    assert.deepEqual([history.nextUndo()?.words, history.nextRedo()?.words], ["Deleted lamp", "Added lamp"])
    history.read()
    await settle()
    return [history.nextUndo()?.words, history.nextRedo()?.words]
  }

  it("is offered by neither Undo nor Redo, though this page did it", async () => {
    assert.deepEqual(await after([]), [undefined, undefined])
  })

  it("isn't taken for gone where the list only ends before it", async () => {
    const newer = Array.from({ length: 50 }, (_, i) => entry(`n${i}`, "Moved note", SCOPE_CANVAS, { at_ms: 9000 - i }))
    assert.deepEqual((await after(newer))[1], "Added lamp")
  })
})

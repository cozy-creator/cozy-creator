import assert from "node:assert/strict"
import { describe, it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

const root = fileURLToPath(new URL("..", import.meta.url))
const sha = (hex) => `sha256:${hex.repeat(64).slice(0, 64)}`

function makeCharacterNode(ui = {}, overrides = {}) {
  const face1 = sha("a")
  const body1 = sha("b")
  const face4 = sha("c")
  const body4 = sha("d")
  const bodyWinter = sha("e")
  const asset = {
    name: "Actor",
    standing: "current",
    making: [],
    takes: [],
    kind: "image",
    noun: "version",
    versions: 4,
    version: 4,
    pinned: false,
    starred: false,
    work: [],
    files: {},
    status: "version 4",
    reads: [],
    missing: [],
    unused: [],
    unseen: [],
    prefixes: [
      {
        number: 1,
        id: "take-1",
        prefix: "bbbbbbbb",
        character_look: "default",
        main: { output: "body", path: "files/body1.webp", sha256: body1, field: "image", width: 2048, height: 2048, alpha: false, absent: false, metadata: {} },
        face: { output: "face", path: "files/face1.png", sha256: face1, field: "image", width: 2048, height: 1024, alpha: false, absent: false, metadata: {} },
        calls: [],
        ended: "",
        from: [],
        without: [],
      },
      {
        number: 2,
        id: "take-2",
        prefix: "eeeeeeee",
        character_look: "winter",
        main: { output: "image", path: "files/winter2.webp", sha256: bodyWinter, field: "image", width: 2048, height: 2048, alpha: false, absent: false, metadata: {} },
        face: { output: "face", path: "files/face1.png", sha256: face1, field: "image", width: 2048, height: 1024, alpha: false, absent: false, metadata: {} },
        calls: [],
        ended: "",
        from: [],
        without: [],
      },
      {
        number: 3,
        id: "take-3",
        prefix: "",
        character_look: "default",
        failure: { kind: "unavailable", code: "run_failed", message: "Worker lost" },
        calls: [],
        ended: "",
        from: [],
        without: [],
      },
      {
        number: 4,
        id: "take-4",
        prefix: "dddddddd",
        character_look: "default",
        main: { output: "body", path: "files/body4.webp", sha256: body4, field: "image", width: 2048, height: 2048, alpha: false, absent: false, metadata: {} },
        face: { output: "face", path: "files/face4.png", sha256: face4, field: "image", width: 2048, height: 1024, alpha: false, absent: false, metadata: {} },
        calls: [],
        ended: "",
        from: [],
        without: [],
      },
    ],
    fields: {
      node_kind: "image",
      character: {
        raws: ["<Photo.1>"],
        rawPins: [{ sha256: sha("1") }],
        looks: [
          {
            id: "default",
            name: "Default",
            prompt: "",
            approved: "take-1",
            takes: [
              { id: "take-1", body: body1, face: face1, description: "Default one", prompt: "" },
              { id: "take-4", body: body4, face: face4, description: "Default four", prompt: "" },
            ],
          },
          {
            id: "winter",
            name: "Winter",
            prompt: "Wool coat",
            sourceLookId: "default",
            fromTakeId: "take-1",
            approved: "take-2",
            takes: [
              { id: "take-2", body: bodyWinter, face: face1, description: "Wool coat", prompt: "Wool coat" },
            ],
          },
        ],
      },
    },
    ...overrides.asset,
  }
  return {
    id: "node-actor",
    localName: "Actor",
    serverName: "Actor",
    serverAsset: asset,
    asset,
    overlay: { kind: "idle" },
    pose: { kind: "synced", card: { x: 0, y: 0, collapsed: false } },
    render: overrides.render ?? { kind: "quiet", suppressedTakes: new Set() },
    ui: { here: true, ...ui },
  }
}

describe("Character sheet resolution, failed take scoping, and cancel targeting", () => {
  it("resolves active body/face sheets synchronously, preserves Wander cover, and attributes failed/pending takes per Look", async () => {
    const vite = await createServer({ root, configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
    try {
      const shown = await vite.ssrLoadModule("/src/canvas/shown.ts")
      const controls = await vite.ssrLoadModule("/src/canvas/controls.ts")
      const compare = await vite.ssrLoadModule("/src/canvas/compare.ts")
      const text = await vite.ssrLoadModule("/src/canvas/text.ts")

      // 1. Default Look active body vs active face
      const bodyDefault = makeCharacterNode({ characterLook: "default", viewed: 4, characterSheet: "body" })
      assert.equal(shown.shownOf(bodyDefault)?.path, "files/body4.webp")
      assert.equal(shown.shownOf(bodyDefault)?.number, 4)

      const faceDefault = makeCharacterNode({ characterLook: "default", viewed: 4, characterSheet: "face" })
      assert.equal(shown.shownOf(faceDefault)?.path, "files/face4.png")
      assert.equal(shown.shownOf(faceDefault)?.number, 4)

      // 2. Winter Look inherits face1.png from Default v1 synchronously
      const bodyWinter = makeCharacterNode({ characterLook: "winter", characterSheet: "body" })
      assert.equal(shown.shownOf(bodyWinter)?.path, "files/winter2.webp")
      assert.equal(shown.shownOf(bodyWinter)?.number, 2)

      const faceWinter = makeCharacterNode({ characterLook: "winter", characterSheet: "face" })
      assert.equal(shown.shownOf(faceWinter)?.path, "files/face1.png")
      assert.equal(shown.shownOf(faceWinter)?.number, 2)

      // 3. selectedOnly (Wander) stays on Default's approved take regardless of Focus Look/sheet/preview
      assert.equal(shown.shownOf(faceWinter, true)?.path, "files/body1.webp")
      assert.equal(shown.shownOf(faceWinter, true)?.number, 1)

      // 4. Failed versions stay attributed to their Look and are surfaced by viewedFailedVersion
      const defaultScope = shown.takeScope(makeCharacterNode({ characterLook: "default" }))
      assert.deepEqual(defaultScope.versions.map((v) => v.number), [1, 3, 4])
      const winterScope = shown.takeScope(makeCharacterNode({ characterLook: "winter" }))
      assert.deepEqual(winterScope.versions.map((v) => v.number), [2])

      const viewingFailed = makeCharacterNode({ characterLook: "default", viewed: 3 })
      assert.equal(shown.shownOf(viewingFailed), null)
      assert.equal(shown.viewedFailedVersion(viewingFailed)?.number, 3)

      // 5. Draft mode and watched in-flight takes hide shownOf & viewedFailedVersion
      const drafting = makeCharacterNode({ characterLook: "default", characterDraft: true, viewed: 3 })
      assert.equal(shown.shownOf(drafting), null)
      assert.equal(shown.viewedFailedVersion(drafting), null)
      assert.equal(shown.isDraftMode(drafting), true)

      const watching = makeCharacterNode(
        { characterLook: "winter" },
        {
          asset: { takes: [{ id: "take-live", number: 5, queued: false, run: 77, character_look: "winter" }] },
          render: { kind: "streaming", runNumber: 77, takes: [], watchTakeId: "take-live", canceling: false, suppressedTakes: new Set() },
        },
      )
      assert.equal(shown.shownOf(watching), null)
      assert.deepEqual(shown.activeTakeOf(watching, 77), { id: "take-live", run: 77, queued: false, number: 5, characterLook: "winter" })

      // 6. activeTakeOf resolves exact take for concurrent runs when not watching
      const concurrent = makeCharacterNode(
        { characterLook: "winter" },
        {
          asset: {
            takes: [
              { id: "take-a", queued: false, run: 10, character_look: "default" },
              { id: "take-b", queued: false, run: 11, character_look: "winter" },
            ],
          },
        },
      )
      assert.equal(shown.activeTakeOf(concurrent, 11)?.id, "take-b")
      assert.equal(shown.activeTakeOf(concurrent, 10)?.id, "take-a")

      // 7. Compare candidates include distinct body and face entries with unique keys
      const cands = compare.candidates([bodyDefault.asset])
      assert.equal(cands.filter((c) => c.sheet === "body").length, 3)
      assert.equal(cands.filter((c) => c.sheet === "face").length, 3)
      assert.equal(new Set(cands.map(compare.candidateKey)).size, cands.length)

      // 8. controls.OWN excludes internal Character/platform fields from generic card text rendering
      for (const field of ["character", "asset_type", "starred", "video_timeline"]) {
        assert.ok(controls.OWN.includes(field), `OWN must include ${field}`)
      }
      const fields = controls.fieldsOf(bodyDefault.asset, new Map())
      assert.ok(!fields.some((f) => f.field === "character"))
      assert.equal(text.lineAt(bodyDefault.asset.fields, fields), null)
    } finally {
      await vite.close()
    }
  })
})

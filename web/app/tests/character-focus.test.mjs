import assert from "node:assert/strict"
import { describe, it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

if (typeof globalThis.document === "undefined") {
  globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
}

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

      // With no sheets to show, the last failure of this Look says why (cl-1827)
      const unviewed = makeCharacterNode({ characterLook: "default" })
      assert.equal(shown.failureInView(unviewed, false)?.number, 3)
      assert.equal(shown.failureInView(unviewed, true), null)
      assert.equal(shown.failureInView(viewingFailed, true)?.number, 3)
      assert.equal(shown.failureInView(makeCharacterNode({ characterLook: "winter" }), false), null)
      assert.equal(shown.failureInView(drafting, false), null)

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

function makeImageNode(name, takes, selectedVersion, extra = {}) {
  const prefixes = takes.map((t) => ({
    number: t.number,
    id: t.id,
    prefix: t.sha256.replace(/^sha256:/, "").slice(0, 8),
    main: {
      output: "image",
      path: `files/${name}_${t.number}.png`,
      sha256: t.sha256,
      field: "image",
      width: 1024,
      height: 1024,
      alpha: false,
      absent: false,
      metadata: {},
    },
    calls: [],
    ended: "",
    from: [],
    without: [],
  }))
  const asset = {
    name,
    standing: "current",
    making: [],
    takes: [],
    kind: "image",
    noun: "version",
    versions: prefixes.length,
    version: selectedVersion,
    pinned: selectedVersion !== undefined,
    approved: selectedVersion,
    starred: false,
    work: [],
    files: {},
    status: selectedVersion ? `version ${selectedVersion}` : "no version yet",
    reads: [],
    missing: [],
    unused: [],
    unseen: [],
    prefixes,
    fields: { node_kind: "image", ...(extra.fields ?? {}) },
    ...extra.asset,
  }
  return {
    id: `node-${name.toLowerCase()}`,
    localName: name,
    serverName: name,
    serverAsset: asset,
    asset,
    overlay: { kind: "idle" },
    pose: { kind: "synced", card: { x: 0, y: 0, collapsed: false } },
    render: { kind: "quiet", suppressedTakes: new Set() },
    ui: { here: false, ...(extra.ui ?? {}) },
  }
}

function makeMockStore(initialNodes) {
  const byName = new Map(initialNodes.map((n) => [n.localName, n]))
  const byId = new Map(initialNodes.map((n) => [n.id, n]))
  const store = {
    active: true,
    ports: {
      placeFiles(files, { saved }) {
        for (const f of files) {
          const placedName = f.name.replace(/\.[^.]+$/, "")
          saved(placedName)
        }
      },
    },
    get(name) {
      return byName.get(name)
    },
    getById(id) {
      return byId.get(id)
    },
    deleteNode(name) {
      const node = byName.get(name)
      if (!node) return
      byName.delete(name)
      byId.delete(node.id)
    },
    putNode(node) {
      byName.set(node.localName, node)
      byId.set(node.id, node)
    },
    mentionOf(said) {
      const exact = byName.get(said)
      if (exact) return { name: exact.localName }
      const match = /^(.+)\.(\d+)$/.exec(said)
      if (match && byName.has(match[1])) {
        return { name: match[1], number: Number(match[2]) }
      }
      return null
    },
    async setField(localName, field, value) {
      const node = byName.get(localName)
      if (!node?.asset) return false
      node.asset = { ...node.asset, fields: { ...node.asset.fields, [field]: value } }
      return true
    },
    setDraft(localName, field, value) {
      void this.setField(localName, field, value)
    },
  }
  return store
}

describe("Character live unpinned vs pinned raw references (cl-1479)", () => {
  it("stores <Portrait> unpinned on node drop, live-resolves selected take switches, and pins <Portrait.N> on take drop or import", async () => {
    const vite = await createServer({ root, configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
    try {
      const model = await vite.ssrLoadModule("/src/canvas/character/model.ts")
      const edit = await vite.ssrLoadModule("/src/canvas/character/edit.ts")
      const references = await vite.ssrLoadModule("/src/canvas/character/references.ts")

      const sha1 = sha("1")
      const sha2 = sha("2")
      const shaImport = sha("3")

      const actor = makeCharacterNode({}, {
        asset: {
          fields: {
            node_kind: "image",
            character: model.initialCharacter(),
          },
        },
      })
      const portrait = makeImageNode("Portrait", [
        { number: 1, id: "p-take-1", sha256: sha1 },
        { number: 2, id: "p-take-2", sha256: sha2 },
      ], 1)
      const imported = makeImageNode("Uploaded", [
        { number: 1, id: "imp-take-1", sha256: shaImport },
      ], 1)
      const store = makeMockStore([actor, portrait, imported])

      // 1. Dragging node `Portrait` stores unpinned `<Portrait>` with null rawPin and deduplicates repeats.
      edit.addPhotos(store, actor.id, ["Portrait"])
      edit.addPhotos(store, actor.id, ["Portrait"])
      let character = model.characterOf(actor.asset.fields.character)
      assert.deepEqual(character.raws, ["<Portrait>"])
      assert.deepEqual(character.rawPins, [null])

      // Live resolution picks Portrait's active take 1.
      let refs = references.characterReferences(store, "Actor", character)
      assert.equal(refs.length, 1)
      assert.equal(refs[0].mention, "Portrait")
      assert.equal(refs[0].displayName, "Portrait")
      assert.equal(refs[0].sha256, sha1)
      assert.equal(refs[0].missing, false)
      assert.equal(refs[0].clickable, true)

      // 2. Switching Portrait's active take from 1 -> 2 immediately updates `<Portrait>` thumbnail digest!
      portrait.asset = { ...portrait.asset, version: 2, approved: 2 }
      refs = references.characterReferences(store, "Actor", character)
      assert.equal(refs[0].sha256, sha2)
      assert.equal(refs[0].missing, false)

      // 3. Dragging specific takes `Portrait.1` and `Portrait.2` stores pinned mentions,
      //    deduplicates `<Portrait.1>` repeats, and allows distinct take `<Portrait.2>`.
      edit.addPhotos(store, actor.id, ["Portrait.1"])
      edit.addPhotos(store, actor.id, ["Portrait.1"])
      edit.addPhotos(store, actor.id, ["Portrait.2"])
      character = model.characterOf(actor.asset.fields.character)
      assert.deepEqual(character.raws, ["<Portrait>", "<Portrait.1>", "<Portrait.2>"])
      assert.deepEqual(character.rawPins, [
        null,
        { sha256: sha1, takeId: "p-take-1" },
        { sha256: sha2, takeId: "p-take-2" },
      ])

      // `<Portrait>` follows take 2 while `<Portrait.1>` stays locked to take 1!
      refs = references.characterReferences(store, "Actor", character)
      assert.equal(refs[0].sha256, sha2)
      assert.equal(refs[1].sha256, sha1)
      assert.equal(refs[1].displayName, "Portrait.1")
      assert.equal(refs[2].sha256, sha2)

      // 4. importRaws pins `<Uploaded.1>` with its RawPin.
      edit.importRaws(store, actor, [{ name: "Uploaded.png", type: "image/png" }])
      character = model.characterOf(actor.asset.fields.character)
      assert.deepEqual(character.raws, ["<Portrait>", "<Portrait.1>", "<Portrait.2>", "<Uploaded.1>"])
      assert.deepEqual(character.rawPins[3], { sha256: shaImport, takeId: "imp-take-1" })

      // 5. Deleting Portrait makes unpinned `<Portrait>` missing (never falling back to any stale rawPin),
      //    while pinned `<Portrait.1>` still displays via its saved rawPin (non-clickable).
      store.deleteNode("Portrait")
      const withStalePin = {
        ...character,
        rawPins: [{ sha256: sha1, takeId: "p-take-1" }, ...character.rawPins.slice(1)],
      }
      refs = references.characterReferences(store, "Actor", withStalePin)
      assert.equal(refs[0].missing, true)
      assert.equal(refs[0].sha256, undefined)
      assert.equal(refs[0].clickable, false)
      assert.equal(refs[1].missing, false)
      assert.equal(refs[1].sha256, sha1)
      assert.equal(refs[1].clickable, false)

      // 6. characterOf accepts pin-less legacy/apply JSON and normalizes rawPins to nulls.
      const pinless = model.characterOf({
        raws: ["<Uploaded>"],
        looks: [{ id: "default", name: "Default", prompt: "", takes: [] }],
      })
      assert.deepEqual(pinless.raws, ["<Uploaded>"])
      assert.deepEqual(pinless.rawPins, [null])

      // 7. removeRaw removes both raws[i] and rawPins[i] cleanly.
      edit.removeRaw(store, actor.id, "<Portrait.1>")
      character = model.characterOf(actor.asset.fields.character)
      assert.deepEqual(character.raws, ["<Portrait>", "<Portrait.2>", "<Uploaded.1>"])
      assert.equal(character.rawPins.length, 3)
      assert.equal(character.rawPins[0], null)
      assert.equal(character.rawPins[1].sha256, sha2)
      assert.equal(character.rawPins[2].sha256, shaImport)

      // 8. Reusing a deleted pinned source's name for a replacement image OR video node must
      //    never hijack or break the saved rawPin, and malformed raw mentions are marked missing.
      const shaReplacement = sha("9")
      const shaVideo = sha("8")
      const pinnedChar = model.characterOf({
        raws: ["<Portrait.1>", "<Portrait>", "<edit:Portrait>", "<Portrait:0-24>", "<self.1>"],
        rawPins: [{ sha256: sha1, takeId: "p-take-1" }, null, null, null, null],
        looks: [{ id: "default", name: "Default", prompt: "", takes: [] }],
      })
      store.putNode(makeImageNode("Portrait", [
        { number: 1, id: "p-replacement-1", sha256: shaReplacement },
      ], 1))
      refs = references.characterReferences(store, "Actor", pinnedChar)
      // Pinned `<Portrait.1>` stays locked to sha1 (non-clickable since the replacement differs).
      assert.equal(refs[0].sha256, sha1)
      assert.equal(refs[0].missing, false)
      assert.equal(refs[0].clickable, false)
      // Unpinned `<Portrait>` dynamically follows the replacement image node.
      assert.equal(refs[1].sha256, shaReplacement)
      assert.equal(refs[1].missing, false)
      assert.equal(refs[1].clickable, true)
      // Malformed raw mentions are rejected as missing.
      for (const idx of [2, 3, 4]) {
        assert.equal(refs[idx].missing, true)
        assert.equal(refs[idx].sha256, undefined)
        assert.equal(refs[idx].clickable, false)
      }

      // Replacing `Portrait` with a video node keeps pinned `<Portrait.1>` intact while unpinned `<Portrait>` is missing.
      const videoNode = makeImageNode("Portrait", [{ number: 1, id: "v-replacement-1", sha256: shaVideo }], 1, {
        fields: { node_kind: "video" },
        asset: { kind: "video" },
      })
      videoNode.asset.prefixes[0].main.field = "video"
      store.putNode(videoNode)
      refs = references.characterReferences(store, "Actor", pinnedChar)
      assert.equal(refs[0].sha256, sha1)
      assert.equal(refs[0].missing, false)
      assert.equal(refs[0].clickable, false)
      assert.equal(refs[1].missing, true)
      assert.equal(refs[1].sha256, undefined)
      assert.equal(refs[1].clickable, false)
    } finally {
      await vite.close()
    }
  })
})

// A file dropped on the page while Calcifer doesn't have it yet (cl-1594): the page's own store, placer and queue, with Calcifer's answers
// played here so an upload lasts as long as a test wants.
import assert from "node:assert/strict"
import { after, afterEach, beforeEach, describe, it } from "node:test"
import { createServer } from "vite"

const listeners = {}
const storage = () => {
  const held = new Map()
  return { held, getItem: (key) => held.get(key) ?? null, setItem: (key, value) => held.set(key, String(value)), removeItem: (key) => held.delete(key) }
}
Object.assign(globalThis, {
  sessionStorage: storage(),
  localStorage: storage(),
  addEventListener: (type, listener) => (listeners[type] ??= []).push(listener),
  removeEventListener() {},
  window: globalThis,
  innerWidth: 1600,
  innerHeight: 900,
  document: { visibilityState: "visible", addEventListener() {}, removeEventListener() {}, elementsFromPoint: () => [], querySelector: () => null },
  requestAnimationFrame: (run) => setTimeout(run, 0),
  cancelAnimationFrame: clearTimeout,
})
const vite = await createServer({
  configFile: false,
  appType: "custom",
  logLevel: "error",
  optimizeDeps: { noDiscovery: true, include: [] },
  server: { middlewareMode: true, ws: false, watch: null, fs: { strict: false } },
})
after(() => vite.close())
const load = (path) => vite.ssrLoadModule(`/src/${path}.ts`)
const { CanvasStore } = await load("canvas/CanvasStore")
const { optimisticTakesOf, sentFieldsOf } = await load("canvas/state/types")
const { Placer } = await load("canvas/place")
const { Outbox } = await load("api/outbox")
const { addPhotos } = await load("canvas/character/edit")
const { characterOf } = await load("canvas/character/model")
const { ApiError } = await load("api/client")
const { protectProjectView } = await load("app/view")
const { mergeValue, same } = await load("canvas/words")

const settled = (ms = 60) => new Promise((done) => setTimeout(done, ms))
let made = 0
const picture = (name) => {
  const bytes = new Uint8Array(64)
  bytes.set([0x89, 0x50, 0x4e, 0x47, 13, 10, 26, 10, 0, 0, 0, 13, 0x49, 0x48, 0x44, 0x52, 0, 0, 0, 64, 0, 0, 0, 64])
  bytes[40] = ++made
  return new File([bytes], name, { type: "image/png" })
}
const tool = { id: "t/img", label: "Img", name: "Img", makes: "image", fields: [{ field: "prompt", type: "prompt", label: "Prompt" }] }
const card = (name, prompt) => ({ name, standing: "missing", kind: "image", noun: "version", tool: tool.id, versions: 0, last_number: 0, status: "", fields: { prompt, node_kind: "image" }, etag: `of ${name}`, chosen: [] })
const chat = { id: "t/chat", label: "Chat", name: "Chat", makes: "text", fields: [{ field: "prompt", type: "prompt", label: "Prompt" }, { field: "messages", type: "group", list: true, label: "Messages" }] }
const main = { output: "image", field: "image", path: "files/a.png", sha256: "aa".repeat(32), width: 64, height: 64 }
const hero = { name: "hero", standing: "current", kind: "image", noun: "version", versions: 1, last_number: 1, prefixes: [{ number: 1, prefix: "aa", main }], version: 1, approved: 1, pinned: true, status: "", fields: { node_kind: "image" }, etag: "of hero", ...main }

describe("A file dropped in New run", () => {
  it("leaves the form without a word when it's stopped in the queue, and says why when it fails", async () => {
    const { send } = await vite.ssrLoadModule("/src/panels/FileDrop.tsx")
    const { moving, stopMoving } = await load("api/moving")
    const row = async (held, meanwhile) => {
      const told = []
      const sending = send({ held }, picture("lantern.png"), new AbortController().signal, (change) => told.push(change))
      await meanwhile?.()
      assert.equal(await sending, undefined)
      assert.equal(moving.get().length, 0)
      return told.at(-1)
    }
    const stopped = async () => {
      while (!moving.get().length) await settled(5)
      assert.equal(stopMoving(moving.get()[0].id), true)
    }
    assert.equal(await row(() => new Promise(() => {}), stopped), null)
    assert.equal((await row(async () => { throw new Error("There's no room") })).failed, "There's no room")
  })
})

describe("A Timeline's shape", () => {
  const clip = (width, height, more) => ({ clip: `<c${width}>`, name: `c${width}`, field: "video", width, height, holds: 48, ...more })
  it("comes from its first clip once, and no clip changes it after that", async () => {
    const { cutFields, cutShape } = await load("canvas/timeline/model")
    const [tall, wide, odd] = [clip(720, 1280), clip(1344, 768), clip(1000, 700)]
    const shape = (before, after, own) => cutFields([{ clips: before }], [{ clips: after }], own).aspect_ratio
    assert.equal(cutShape([]), "16:9")
    assert.deepEqual([tall, wide, odd].map((one) => cutShape([one])), ["9:16", "16:9", "3:2"])
    assert.equal(shape([], [tall, wide], undefined), "9:16")
    assert.equal(shape([], [wide], "1:1"), undefined, "the person moved it first")
    assert.equal(shape([tall], [wide, tall], undefined), "9:16", "one without a shape keeps what it showed")
    assert.equal(shape([], [{ clip: "<new>" }], undefined), undefined, "a file that isn't measured yet says nothing")
  })
  it("is its film's own where the first clip only rounds its size, and such a clip fills it either way", async () => {
    const { cutShape, filmAspect, liesIn } = await load("canvas/timeline/model")
    const wide = clip(1344, 768), tall = clip(720, 1280)
    const rotated = clip(1920, 1080, { display_aspect: 9 / 16 })
    const anamorphic = clip(1440, 1080, { display_aspect: 16 / 9 })
    assert.equal(filmAspect("16:9", [wide, tall]), 1344 / 768)
    assert.equal(filmAspect("16:9", [wide], "1080p"), 16 / 9)
    assert.equal(filmAspect("16:9", [tall, wide]), 16 / 9)
    assert.equal(cutShape([rotated]), "9:16")
    assert.equal(cutShape([anamorphic]), "16:9")
    assert.equal(filmAspect("9:16", [rotated]), 9 / 16)
    assert.equal(filmAspect("16:9", [anamorphic]), 16 / 9)
    assert.deepEqual(
      [
        liesIn(wide, "fit", 16 / 9),
        liesIn(tall, "fit", 16 / 9),
        liesIn(rotated, "fit", 16 / 9),
        liesIn(anamorphic, "fit", 16 / 9),
        liesIn({ ...tall, framing: "fill" }, "fit", 16 / 9),
        liesIn({ ...tall, framing: "fit" }, "fill", 16 / 9),
      ],
      ["fill", "fit", "fit", "fill", "fill", "fit"],
    )
  })
  it("comes back with the version an edit carries on from, with all that version was cut with", async () => {
    const { broughtBack } = await load("canvas/timeline/model")
    const first = { fps: 24, aspect_ratio: "9:16", tracks: [] }
    assert.deepEqual(broughtBack(first, { aspect_ratio: "16:9", framing: "fit", resolution: "720p" }), { aspect_ratio: "9:16", resolution: null, framing: null })
    assert.deepEqual(broughtBack(first, { fps: 24, aspect_ratio: "9:16", framing: "fill" }), {}, "nothing's said that's so already")
    assert.deepEqual(broughtBack({ fps: 30, tracks: [] }, {}), { fps: 30 })
  })
  it("has one film for each way it's cut: the one of now stands, whatever else was cut since or before", async () => {
    const { filmOf, isCutNow, lookOf } = await load("canvas/timeline/model")
    const made = (sha256, more) => ({ clip: "<a>", sha256, ...more })
    const cut = (clips, more) => ({ fps: 24, tracks: [{ clips }], ...more })
    const film = (number, timeline) => ({ number, timeline, main: { path: `${number}.mp4` } })
    const now = cut([made("a", { in: 0 }), { clip: "<b>", missing: "no version yet" }], { framing: "fill" })
    const asset = { timeline: now, prefixes: [film(1, cut([made("a")])), film(2, cut([made("a")], { resolution: "720p" })), film(3, cut([made("a", { out: 5 })])), film(4, cut([made("c")]))] }
    assert.equal(filmOf(asset, lookOf(now)).main.path, "1.mp4")
    assert.equal(filmOf(asset, lookOf(cut([made("a")], { framing: "fit" }))), undefined)
    assert.equal(isCutNow(asset.prefixes[1].timeline, asset), false, "another size is another film")
  })
  it("prefers a film that's on this computer", async () => {
    const { filmOf, lookOf } = await load("canvas/timeline/model")
    const timeline = { fps: 24, tracks: [{ clips: [{ clip: "<a>", sha256: "a" }] }] }
    const asset = { timeline, prefixes: [{ number: 1, timeline, main: { path: "here.mp4" } }, { number: 2, timeline, main: { path: "there.mp4", absent: true } }] }
    assert.equal(filmOf(asset, lookOf(timeline)).main.path, "here.mp4")
  })
  it("names every clip an export goes without, and why", async () => {
    const { lacks } = await vite.ssrLoadModule("/src/canvas/timeline/FilmActions.tsx")
    const without = (name, missing) => ({ clip: `<${name}>`, missing })
    assert.deepEqual(lacks([{ clip: "<a>", sha256: "a" }]), [])
    assert.deepEqual(
      lacks([without("still", "no version yet"), without("shot", "no version yet"), without("old", "no longer in the project"), without("far", "not on this computer"), without("shot", "no version yet")]),
      ["still and shot aren't made yet.", "old isn't in the project any more.", "far is not on this computer."],
    )
  })
  it("lets clips stand apart, and writes only where one doesn't follow the one before", async () => {
    const { clipAt, closed, lay, letGo, resized, sameCut, snapped, split, trimmedIn, trimmedOut, wire, without } = await load("canvas/timeline/model")
    // 48 frames each: a at 0, b at 48, c at 96.
    const [a, b, c] = ["a", "b", "c"].map((name) => ({ clip: `<${name}>`, sha256: name, path: name, field: "video", holds: 48 }))
    const film = [a, b, c]
    const at = (clips) => lay(clips, 24, 1).placed.map((held) => `${held.clip.sha256}${held.at}`).join(" ")
    const says = (clips) => wire([{ clips }]).tracks[0].clips.map((clip) => clip.at ?? "-").join(" ")
    const both = (clips) => [at(clips), says(clips)]
    // Dragged into the open it stays there, and the others where they were.
    const right = letGo(film, 24, 2, 120)
    assert.deepEqual([both(right.clips), right.index], [["a0 b48 c120", "- - 120"], 2])
    const front = letGo(film, 24, 0, 200)
    assert.deepEqual([both(front.clips), front.index], [["b48 c96 a200", "48 - 200"], 2])
    // Let go on another one, it takes the nearer side of it, and that one makes room.
    assert.deepEqual(both(letGo(film, 24, 2, 10).clips), ["c0 a48 b96", "- - -"])
    assert.deepEqual(both(letGo(film, 24, 0, 60).clips), ["a48 b96 c144", "48 - -"])
    // Changing places in a row without gaps leaves none, whichever way.
    assert.deepEqual(both(letGo(film, 24, 0, 80).clips), ["b0 a48 c96", "- - -"])
    assert.deepEqual(both(letGo(film, 24, 0, 144).clips), ["b0 c48 a96", "- - -"])
    assert.deepEqual(both(letGo(film, 24, 1, 5).clips), ["b0 a48 c96", "- - -"])
    // It's the hand that counts: past the middle of the next, not before.
    assert.deepEqual([letGo(film, 24, 0, 30, 74).index, letGo(film, 24, 0, 30, 70).index], [1, 0])
    // Put into a gap, it takes that room, and what it had closes: 100 frames before c.
    const wide = [a, b, { ...c, at: 196 }]
    assert.deepEqual(both(letGo(wide, 24, 0, 96).clips), ["b0 a48 c148", "- - 148"], "behind the one before")
    assert.deepEqual(both(letGo(wide, 24, 0, 148).clips), ["b0 a100 c148", "- 100 -"], "to the one after")
    // Little that's left at its other side closes too; more stays.
    const tight = [a, b, { ...c, at: 150 }]
    assert.deepEqual(both(letGo(tight, 24, 0, 96, 96, 8).clips), ["b0 a48 c96", "- - -"])
    assert.deepEqual(both(letGo(tight, 24, 0, 102, 102, 8).clips), ["b0 a48 c96", "- - -"])
    assert.deepEqual(both(letGo(tight, 24, 0, 96, 96, 4).clips), ["b0 a48 c102", "- - 102"])
    // In its own place: a little to the side it springs back, clearly away it stays.
    assert.deepEqual(both(letGo(film, 24, 1, 52, 76, 8).clips), ["a0 b48 c96", "- - -"])
    assert.deepEqual(both(letGo(film, 24, 1, 70, 94, 8).clips), ["a0 b70 c118", "- 70 -"])
    // Its ends meet the others' and the playhead.
    assert.deepEqual([snapped(right.clips, 24, 2, 100, 0, 6), snapped(right.clips, 24, 2, 110, 0, 6), snapped(right.clips, 24, 2, 150, 200, 6)], [{ at: 96, line: 96 }, { at: 110 }, { at: 152, line: 200 }])
    // Taken out, or shortened at either end, what follows moves up with its gaps. Across a gap it stays.
    assert.deepEqual(both(without(film, 24, 1)), ["a0 c48", "- -"])
    assert.deepEqual(both(without(wide, 24, 0)), ["b0 c148", "- 148"])
    const shorter = resized(film, 24, 0, "out", trimmedOut(a, 24, -20))
    assert.deepEqual(both(shorter), ["a0 b28 c76", "- - -"])
    assert.deepEqual(both(resized(film, 24, 1, "in", trimmedIn(b, 24, 10))), ["a0 b48 c86", "- - -"])
    // In the hand its start stays under that, and the rest where it was.
    assert.deepEqual(both(resized(film, 24, 1, "in", trimmedIn(b, 24, 10), true)), ["a0 b58 c96", "- 58 -"])
    assert.deepEqual(both(resized(wide, 24, 0, "out", trimmedOut(a, 24, -20))), ["a0 b28 c176", "- - 176"])
    const later = [a, { ...b, at: 100 }, c]
    assert.deepEqual(both(resized(later, 24, 0, "out", trimmedOut(a, 24, -20))), ["a0 b100 c148", "- 100 -"])
    assert.deepEqual(both(resized(later, 24, 1, "in", trimmedIn(b, 24, 10))), ["a0 b110 c148", "- 110 -"])
    assert.deepEqual(both(closed(later, 24, 1)), ["a0 b48 c96", "- - -"])
    // Longer again, the others make room.
    assert.ok(sameCut(resized(shorter, 24, 0, "out", trimmedOut(shorter[0], 24, 20)), film))
    const still = { clip: "<s>", sha256: "s", field: "image", frames: 24 }
    assert.deepEqual(both(resized([still, { ...b, at: 40 }, c], 24, 0, "out", { ...still, frames: 60 })), ["s0 b60 c108", "- - -"])
    // A longer take pushes what follows; one that's shorter lets it follow where nobody put it.
    assert.equal(at([{ ...a, holds: 96 }, { ...b, at: 60 }, c]), "a0 b96 c144")
    assert.equal(at([{ ...a, holds: 24 }, b, c]), "a0 b24 c72")
    // Nothing is there in a gap, and a clip cut in two stays together.
    const apart = lay([{ ...a, at: 24 }, { ...b, at: 100 }], 24, 1)
    assert.deepEqual([10, 30, 80, 120, 500].map((frame) => clipAt(apart, frame)?.clip.sha256), [undefined, "a", undefined, "b", "b"])
    assert.deepEqual(both(split([{ ...a, at: 24 }, b], 24, 34).clips), ["a24 a34 b72", "24 - -"])
  })
  it("has rows: a clip let go over or under them all makes one, an empty one goes, and the film's own is known", async () => {
    const { allClips, coverOf, lay, lookOf, ownOf, putInto, sameRows, snapped, takenOut, tidied, wire } = await load("canvas/timeline/model")
    // 48 frames each: a at 0, b at 48, c at 96.
    const [a, b, c] = ["a", "b", "c"].map((name) => ({ clip: `<${name}>`, sha256: name, path: name, field: "video", holds: 48 }))
    const film = [{ clips: [a, b, c] }]
    const says = (rows) => rows.map((row) => `${row.main ? "own: " : ""}${lay(row.clips, 24, 1).placed.map((held) => `${held.clip.sha256}${held.at}`).join(" ")}`)
    const moved = (rows, row, index, into, to, hand = to, near = 0) => {
      const next = putInto(takenOut(rows, 24, row, index), 24, into, rows[row].clips[index], to, hand, near)
      return { ...tidied(next.rows, next.row), index: next.index }
    }
    // Over the first two. What followed it moves up, as when it's deleted.
    const over = moved(film, 0, 1, 1, 24)
    assert.deepEqual([says(over.rows), over.row, over.index], [["a0 c48", "b24"], 1, 0])
    assert.deepEqual(wire(over.rows), { tracks: [{ clips: [{ clip: "<a>" }, { clip: "<c>" }] }, { clips: [{ clip: "<b>", at: 24 }] }] })
    // Under them, the film's own row says that it is.
    const under = moved(film, 0, 2, -1, 0)
    assert.deepEqual([says(under.rows), under.row, ownOf(under.rows)], [["c0", "own: a0 b48"], 0, 1])
    assert.deepEqual(wire(under.rows).tracks[1], { main: true, clips: [{ clip: "<a>" }, { clip: "<b>" }] })
    assert.deepEqual(allClips(under.rows).map(({ sha256 }) => sha256), ["a", "b", "c"], "the film's own first")
    // Back into it, its row is gone, and the mark with it.
    const back = moved(under.rows, 0, 0, 1, 96)
    assert.deepEqual([says(back.rows), back.row, back.index], [["a0 b48 c96"], 0, 2])
    assert.ok(sameRows(back.rows, film))
    // On another clip, that makes the room there isn't before it.
    assert.deepEqual(says(moved(over.rows, 0, 0, 1, 30, 40).rows), ["c0", "a0 b48"])
    // The film's own stays when it's empty.
    assert.deepEqual(says(moved([{ clips: [a] }], 0, 0, -1, 0).rows), ["a0", "own: "])
    // The only one of the highest row, pulled above that, is where it was.
    assert.ok(sameRows(moved(over.rows, 1, 0, 2, 24).rows, over.rows))
    assert.notEqual(lookOf({ fps: 24, tracks: over.rows }), lookOf({ fps: 24, tracks: [{ clips: [...over.rows[0].clips, ...over.rows[1].clips] }] }))
    assert.deepEqual(snapped([b], 24, 0, 45, 200, 6, [48]), { at: 48, line: 48 }, "to an end in another row")

    // Seen: the highest there is, else the film's own, else what's under it.
    const seen = (rows) => {
      const layouts = rows.map((clips) => lay(clips, 24, 1))
      const cover = coverOf(layouts, 1, Math.max(...layouts.map(({ frames }) => frames)))
      return cover.placed.map((held) => `${held.clip.sha256} ${held.at}+${held.frames} from ${held.in}, black ${held.gap}`)
    }
    assert.deepEqual(seen([[], [a, b], [{ ...c, at: 24 }]]), ["c 24+48 from 0, black 24"], "over a seam it's one piece")
    assert.deepEqual(seen([[{ ...c, at: 24 }], [a, { ...b, at: 60 }], []]), ["c 48+12 from 24, black 48"], "in a gap")
    assert.deepEqual(seen([[{ ...c, at: 100 }], [a], []]), ["c 100+48 from 0, black 100"], "past its end")
    const top = [{ ...c, sha256: "d", at: 30, out: 12 }]
    assert.deepEqual(seen([[], [a, b], [{ ...c, at: 24 }], top]), ["c 24+6 from 0, black 24", "d 30+12 from 0, black 0", "c 42+30 from 18, black 0"])
    assert.deepEqual(seen([[], [a, b], [{ ...c, at: 24, missing: "no version yet", planned: 48 }]]), [], "one that isn't made yet covers nothing")
  })
  it("shows the frame an end is pulled to by the cut that makes, and never opens the clip beside it", async () => {
    const { Preview } = await load("canvas/timeline/Preview")
    const { inSteps, lay } = await load("canvas/timeline/model")
    const preview = new Preview({}, "p"), opened = []
    preview.load = async (path) => (opened.push(path), false)
    const cut = (out) => lay([{ clip: "<a>", path: "a.mp4", sha256: "a", field: "video", holds: 240, out }, { clip: "<b>", path: "b.mp4", sha256: "b", field: "video", holds: 240 }], 24, 1)
    preview.edit(cut(48), 24)
    preview.seek(47)
    for (const out of [60, 90, 30, 200]) preview.edit(cut(out), 24, out - 1)
    assert.deepEqual([preview.frame.get(), preview.showing.get(), new Set(opened)], [199, 0, new Set(["a.mp4"])])
    // Over a gap nothing is kept of the clip before it, so it can't stand in for the one after.
    preview.kept.set({ path: "a.mp4", at: 1 })
    preview.edit(lay([{ clip: "<a>", path: "a.mp4", sha256: "a", field: "video", holds: 240, out: 48 }, { clip: "<b>", path: "b.mp4", sha256: "b", field: "video", holds: 240, at: 100 }], 24, 1), 24, 70)
    assert.deepEqual([preview.showing.get(), preview.kept.get()], [null, null])
    preview.edit(cut(200), 24, 199)
    // As the page then draws that cut, it's there already.
    const before = opened.length
    preview.edit(cut(200), 24)
    assert.equal(opened.length, before)
    assert.deepEqual([31, 100, 290, 5000].map((frames) => inSteps(frames, 24, { min: 5, max: 60, step: 1 })), [5, 5, 12, 60])
  })
  it("says a name as people read it", async () => {
    const { readable } = await load("canvas/names")
    assert.deepEqual(["Losing_control", "shot_the_door", "Shot_2", "Shot", "pier"].map(readable), ["Losing control", "the door", "Shot 2", "Shot", "pier"])
  })
  it("says a time as people read it", async () => {
    const { clockAt, rulerLabel } = await load("canvas/timeline/model")
    assert.deepEqual([0, 47, 1512].map((frame) => clockAt(frame, 24)), ["0:00", "0:01", "1:03"])
    assert.deepEqual([24, 36, 25].map((frame) => rulerLabel(frame, 24)), ["0:01", "0:01.5", "0:01.04"])
  })
  it("keeps a clip's own way as the clip is cut in two and written", async () => {
    const { split, wire } = await load("canvas/timeline/model")
    const cut = split([clip(720, 1280, { framing: "fit" }), clip(1344, 768)], 24, 20)
    assert.deepEqual(wire([{ clips: cut.clips }]).tracks[0].clips, [{ clip: "<c720>", out: 20, framing: "fit" }, { clip: "<c720>", in: 20, framing: "fit" }, { clip: "<c1344>" }])
  })
})

describe("While a dropped file is on its way to Calcifer", () => {
  let id, sent, drafts, uploads, refusal, called, machines, answered, worked, asked, away, outbox, store, placer, assets, client
  const gone = () => { if (away) throw new ApiError(0, { kind: "unavailable", code: "unreachable", message: "Cozy isn't answering" }) }
  /** What Calcifer says has every write before it, and none after. */
  let revision = 0
  const read = (list) => store.applyState({ id, assets: (assets = list), entities: [], seq: ++revision, heads: [`h${revision}`] })
  const open = (...list) => {
    id = `project-${++made}`
    protectProjectView(id, false)
    sent = []
    drafts = new Map()
    uploads = []
    refusal = undefined
    called = (name) => name
    machines = ["m"]
    answered = Promise.resolve()
    worked = undefined
    asked = []
    away = false
    const etags = new Map()
    const held = new Map(list.map(({ name, fields }) => [name, fields]))
    client = {
      held: async () => {
        const upload = Promise.withResolvers()
        uploads.push(upload)
        await upload.promise
        if (refusal) throw refusal
        return [[0, 64]]
      },
      put: async () => true,
      patchAsset: async (_, name, { fields, typed }) => {
        const said = { ...fields, ...typed?.to }
        sent.push(`${name}: ${Object.values(said).map((value) => (typeof value === "string" ? value : JSON.stringify(value))).join()}`)
        const was = etags.get(name) ?? "none"
        const now = Object.fromEntries(Object.entries({ ...held.get(name), ...said }).filter(([, value]) => value !== null))
        if (JSON.stringify(now) !== JSON.stringify(held.get(name))) etags.set(name, `e${++made}`)
        held.set(name, now)
        return { etag: etags.get(name) ?? "none", was, fields: said, heads: [`h${made}`] }
      },
      newAsset: async (_, __, { name, fields }) => (sent.push(`new ${name}: ${fields.prompt ?? ""}`), { name, etag: `e${++made}` }),
      render: async (_, names, __, ___, { question, pickup, video_makes, with: made }) => (gone(), sent.push(`render ${names}${made ? ` with ${made.tool} ${Object.values(made.fields).join(" ")}` : ""}${video_makes ? ` making ${video_makes.join()}` : ""}${question === undefined ? "" : `: ${question}`}${pickup ? ` from ${pickup.take}` : ""}`), {}),
      chatWork: async (_, name, { say, answer }) => (gone(), await worked?.promise, sent.push(`${name}: ${say} ${answer}`), asked),
      refuseWork: async (_, name, { answer }) => (sent.push(`${name}: refuse ${answer}`), []),
      cancelRun: async ({ run }) => (sent.push(`cancel run ${run}`), {}),
      cancelTakes: async (_, takes) => (sent.push(`cancel ${takes}`), {}),
      cancelRender: async (_, names) => (sent.push(`cancel ${names}`), { canceled: [] }),
      addVersion: async (_, name) => (sent.push(`add to ${name}`), { number: 3 }),
      import: async (_, __, { name, source }) => {
        sent.push(`import ${name}`)
        await answered
        return { name: called(name), sha256: source, field: "image", path: "files/x.png" }
      },
      rename: async (_, name, to) => (sent.push(`rename ${name} ${to}`), { from: name, to, versions: 1 }),
      history: async () => ({ entries: [] }),
      canvas: async () => ({ cards: {}, seq: 1 }),
      moveCards: async () => ({ seq: 1 }),
      putDraft: async (_, __, draft, body) => {
        for (const [of, kept] of drafts) if (body?.active) drafts.set(of, { ...kept, active: false })
        if (body) drafts.set(draft, body)
        else drafts.delete(draft)
        return { rev: ++made, takes: [...drafts].map(([of, kept]) => ({ ...kept, id: of })) }
      },
      // The open one's words are the box's.
      patchDraft: async (project, name, draft, { active, fields, typed }) => {
        const said = { ...fields, ...typed?.to }
        const box = () => Object.fromEntries(Object.entries(held.get(name)).filter(([field]) => field !== "node_kind"))
        if (active && !drafts.get(draft).active) {
          for (const [of, kept] of drafts) if (kept.active) drafts.set(of, { ...kept, active: false, fields: box() })
          drafts.set(draft, { ...drafts.get(draft), active: true })
          held.set(name, { node_kind: held.get(name).node_kind, ...drafts.get(draft).fields })
        }
        const answer = drafts.get(draft).active && Object.keys(said).length ? await client.patchAsset(project, name, { fields, typed }) : { etag: `e${made}`, was: "other", fields: said, heads: [`h${made}`] }
        if (!drafts.get(draft).active) drafts.set(draft, { ...drafts.get(draft), fields: { ...drafts.get(draft).fields, ...said } })
        return { ...answer, drafts: { rev: ++made, takes: [...drafts].map(([of, kept]) => ({ ...kept, id: of })) } }
      },
    }
    outbox = new Outbox()
    store = new CanvasStore(new Proxy(client, {
      get: (of, key) => async (...asked) => { try { return await (of[key] ?? (() => ({})))(...asked) } finally { asked.find((one) => one?.heard)?.heard(++revision) } },
      has: () => true,
    }), outbox.scoped(() => store?.projectId ?? id, id), id, [], [], {
      machines: () => machines, askMachine() {}, readAgain() {}, forget() {}, forgotten() {},
    })
    store.addTools([tool, chat])
    store.attach(new Proxy({}, { get: (_, key) => (key === "getNodes" ? () => [] : key === "getViewport" ? () => ({ x: 0, y: 0, zoom: 1 }) : () => undefined) }))
    read(list)
    store.applyCanvas(Object.fromEntries(list.map(({ name }, i) => [name, { x: i * 400, y: 0, w: 240 }])), 0, 1)
    placer = new Placer(store, client, { create: async () => assert.fail(), adopt() {} })
  }
  const drop = async (on) => {
    placer.add([picture("ref.png")], { x: 0, y: 500 }, { placed: (names) => on && store.takeInto(on, names) })
    await settled()
  }
  const landed = async () => {
    for (const upload of uploads.splice(0)) upload.resolve()
    await settled(150)
  }
  const prompt = () => store.valueOf("shot", "prompt")
  const names = () => [...store.byLocalName.keys()].sort()
  beforeEach(() => open(card("shot", "a cat")))
  // Files go one after another, for the whole page.
  afterEach(() => landed())

  describe("a film's export", () => {
    const timeline = { fps: 24, tracks: [{ clips: [{ clip: "<boat>", sha256: "boat" }] }] }
    const film = (more) => ({ ...card("film", ""), kind: "video", tool: "cozy/edit", timeline, ...more })
    const joined = { number: 1, prefix: "f", timeline, main: { ...main, field: "video", path: "files/film.mp4" } }
    const broken = (message) => ({ kind: "failed", code: "ffmpeg", message })
    let exporting, exports, moving, answers, saved
    let lookOf
    const cut = (...clips) => ({ fps: 24, tracks: [{ clips: clips.map((sha256) => ({ clip: `<${sha256}>`, sha256 })) }] })
    const press = (what = { look: lookOf(timeline) }) => void exporting.exportFilm(store, { file: (_, path) => path, download: (path, name) => saved.push(`${name}: ${path}`) }, "film", what)
    const row = () => moving.get().map(({ kind, subject }) => `${kind} ${subject}`)
    const said = () => answers.get().map(({ words }) => words)
    beforeEach(async () => {
      exporting = await load("canvas/timeline/exportFilm")
      ;({ exports } = exporting)
      ;({ lookOf } = await load("canvas/timeline/model"))
      ;({ moving } = await load("api/moving"))
      ;({ answers } = await load("ui/inPlace"))
      answers.set([])
      saved = []
      open(film())
    })

    it("goes on with nothing of it open, has its row, and ends in the file", async () => {
      press()
      press()
      await settled()
      assert.deepEqual(sent, ["render film"], "once")
      assert.deepEqual([row(), exports.get().size], [["edit film"], 1])
      read([film({ standing: "making" })])
      assert.deepEqual([saved, row()], [[], ["edit film"]])
      read([film({ standing: "current", prefixes: [joined] })])
      await settled()
      assert.deepEqual([saved, row(), said(), exports.get().size], [["film: files/film.mp4"], [], [], 0])
    })

    it("ends in the reason when the film can't be put together, and can be pressed again", async () => {
      press()
      await settled()
      read([film({ standing: "making" })])
      read([film({ failure: broken("boat has no picture in it") })])
      await settled()
      assert.equal(said().length, 1)
      assert.match(said()[0], /film wasn't exported: boat has no picture in it/)
      assert.deepEqual([saved, row(), exports.get().size], [[], [], 0])

      // The old failure is still on record as it's asked again.
      press()
      assert.equal(exports.get().size, 1)
      await settled()
      read([film({ standing: "making" })])
      read([film({ standing: "current", prefixes: [joined] })])
      await settled()
      assert.deepEqual(saved, ["film: files/film.mp4"])
    })

    it("says which clip couldn't be read and was left out of the file", async () => {
      press()
      await settled()
      read([film({ standing: "current", prefixes: [{ ...joined, without: ["net: its file can't be read"] }] })])
      await settled()
      assert.deepEqual([saved, said()], [["film: files/film.mp4"], ["film is saved. net was left out: its file can't be read"]])
    })

    it("ends in the reason when Cozy isn't there", async () => {
      client.render = async () => { throw new ApiError(400, { kind: "invalid", code: "invalid", message: "There's no room on this disk" }) }
      press()
      await settled(150)
      assert.match(said()[0] ?? "", /There's no room on this disk/)
      assert.deepEqual([saved, row()], [[], []])
    })

    it("saves the cut that was asked for, though the timeline is changed while it's put together", async () => {
      press()
      await settled()
      read([film({ standing: "making" })])
      read([film({ standing: "making", timeline: cut("net") })])
      assert.deepEqual(saved, [])
      read([film({ standing: "making", timeline: cut("net"), prefixes: [joined] })])
      await settled()
      assert.deepEqual([saved, said(), row(), sent], [["film: files/film.mp4"], [], [], ["render film"]])
    })

    it("waits for a film that's being put together already, and has it put together once", async () => {
      const { isJoining } = exporting
      read([film({ standing: "making" })])
      press()
      await settled()
      assert.deepEqual([sent, row()], [[], ["edit film"]])
      assert.equal(isJoining(store, "film"), true, "the page joins no second one")
      read([film({ standing: "current", prefixes: [joined] })])
      await settled()
      assert.deepEqual([saved, sent, isJoining(store, "film")], [["film: files/film.mp4"], [], false])

      read([film({ standing: "making", timeline: cut("net"), prefixes: [joined] })])
      press({ look: lookOf(cut("net")) })
      read([film({ standing: "making", timeline: cut("boat", "net"), prefixes: [joined] })])
      assert.equal(isJoining(store, "film"), false, "a cut changed since is joined as ever")
      read([film({ standing: "current", timeline: cut("boat", "net"), prefixes: [joined] })])
      await settled()
    })

    it("ends in a word when the cut that was asked for was never put together", async () => {
      press()
      await settled()
      read([film({ standing: "making", timeline: cut("net") })])
      read([film({ standing: "current", timeline: cut("net"), prefixes: [{ ...joined, timeline: cut("net") }] })])
      await settled()
      assert.match(said().join(), /film wasn't exported: It was changed before this film was put together/)
      assert.deepEqual([saved, row(), exports.get().size], [[], [], 0])
    })

    it("ends in a word when it's changed again before the second join", async () => {
      press()
      await settled()
      read([film({ standing: "missing" })])
      await settled()
      assert.deepEqual(sent, ["render film", "render film"])
      read([film({ standing: "missing", timeline: cut("boat", "net") })])
      await settled()
      assert.match(said().join(), /It was changed before this film was put together/)
      assert.deepEqual([saved, row()], [[], []])
    })

    it("takes the cut with what was still being saved at the press", async () => {
      const saving = Promise.withResolvers()
      const { patchAsset } = client
      client.patchAsset = async (...asked) => (await saving.promise, patchAsset(...asked))
      store.setField("film", "framing", "fit")
      press({})
      read([film({ prefixes: [joined] })])
      await settled()
      assert.deepEqual([saved, row()], [[], ["edit film"]], "the film from before the change isn't it")
      saving.resolve()
      await settled(150)
      const timeline = { ...cut("boat"), framing: "fit" }
      read([film({ standing: "current", timeline, fields: { framing: "fit" }, prefixes: [joined, { ...joined, number: 2, timeline, main: { ...joined.main, path: "files/fit.mp4" } }] })])
      await settled()
      assert.deepEqual([saved, said(), row()], [["film: files/fit.mp4"], [], []])
    })

    it("puts the film of the cut of now together here when its file is elsewhere, and says where it is if that brings none", async () => {
      const there = { ...joined, main: { ...joined.main, absent: true, machine: "studio" } }
      read([film({ standing: "current", prefixes: [there] })])
      press()
      await settled()
      assert.deepEqual([sent, said(), row()], [["render film"], [], ["edit film"]])
      read([film({ standing: "current", prefixes: [there, { ...joined, number: 2, main: { ...joined.main, path: "files/here.mp4" } }] })])
      await settled()
      assert.deepEqual([saved, said(), row()], [["film: files/here.mp4"], [], []])

      read([film({ standing: "current", prefixes: [there] })])
      press()
      await settled()
      read([film({ standing: "current", prefixes: [there] })])
      await settled()
      assert.match(said().join(), /film wasn't exported: Its file is on studio/)
      assert.deepEqual([sent, saved.length, row()], [["render film", "render film"], 1, []])
    })

    it("doesn't save another film for one whose file is elsewhere", async () => {
      press({ film: { ...joined, main: { ...joined.main, absent: true, machine: "studio" } }, look: lookOf(timeline) })
      await settled()
      assert.match(said().join(), /film wasn't exported: Its file is on studio/)
      assert.deepEqual([saved, sent, row()], [[], [], []])
    })

    it("says that its project was closed meanwhile, and no name of it", async () => {
      press()
      await settled()
      store.retire()
      await settled()
      assert.deepEqual(said(), ["A film wasn't exported: its project was closed before it was put together"])
      assert.equal(answers.get()[0].project, "", "seen whatever is open")
      assert.deepEqual([saved, row(), exports.get().size], [[], [], 0])
    })

    it("says nothing when its person stops it in the queue", async () => {
      const { stopMoving } = await load("api/moving")
      press()
      await settled()
      stopMoving(moving.get()[0].id)
      await settled()
      read([film({ standing: "current", prefixes: [joined] })])
      await settled()
      assert.deepEqual([saved, said(), row(), exports.get().size], [[], [], [], 0])
    })
  })

  it("holds an older cut to the takes it was cut with", async () => {
    const { heldToTakes } = await load("canvas/timeline/model")
    const take = (number) => ({ number, prefix: `${number}`, main: { ...main, field: "video", sha256: `take ${number}` } })
    const box = { ...hero, name: "boat", kind: "video", prefixes: [take(1), take(2)], version: 2, approved: 2, last_number: 2, sha256: "take 2", field: "video" }
    open(box)
    const cut = (...clips) => heldToTakes(store, clips.map(([clip, sha256, missing]) => ({ clip, sha256, missing })))
    const said = ({ clips, gone, since }) => [clips.map(({ clip }) => clip).join(), gone.join(), since.join()]
    assert.deepEqual(said(cut(["<boat>", "take 1"])), ["<boat.1>", "", ""], "another take is picked by now")
    assert.deepEqual(said(cut(["<boat>", "take 2"])), ["<boat>", "", ""], "the same one still is: it goes on following its box")
    assert.deepEqual(said(cut(["<boat.1>", "take 1"])), ["<boat.1>", "", ""])
    assert.deepEqual(said(cut(["<boat>", "deleted"])), ["<boat>", "boat", ""])
    assert.deepEqual(said(cut(["<boat>", undefined, "no version yet"])), ["<boat>", "", "boat"])
  })

  it("finds the picture a shot begins on, and only a picture that's there", async () => {
    const { beginsOn } = await vite.ssrLoadModule("/src/canvas/timeline/ShotSheet.tsx")
    const video = { ...hero, name: "clip", kind: "video", field: "video", prefixes: [{ number: 1, prefix: "v", main: { ...main, field: "video" } }] }
    open(hero, video, card("on", "<first-frame:hero> She looks up."), card("pinned", "<first-frame:hero.1> She looks up."), card("beside", "<hero> looks up."), card("gone", "<first-frame:nobody> She looks up."), card("moving", "<first-frame:clip> She looks up."))
    const picture = { sha256: main.sha256, aspect: 1 }
    assert.deepEqual(["on", "pinned", "beside", "gone", "moving"].map((name) => beginsOn(store, name)), [picture, picture, undefined, undefined, undefined])
  })

  it("tells a shot that waits for its person from one that's being made", async () => {
    const { shotIs } = await vite.ssrLoadModule("/src/canvas/timeline/ShotSheet.tsx")
    open(card("shot", "a cat"), card("bare", ""), { ...card("made", "a dog"), standing: "making" })
    assert.deepEqual(["shot", "bare", "made"].map((name) => shotIs(store, name)), ["ready", "wordless", "making"])
    machines = []
    store.run("shot")
    await settled()
    assert.equal(shotIs(store, "shot"), "waiting", "no machine to go to")
  })

  it("saves what's typed without it, and then says it before the render that uses it", async () => {
    await drop("shot")
    store.setField("shot", "prompt", "a big cat <ref>")
    store.run("shot")
    await settled()
    assert.equal(prompt(), "a big cat <ref>")
    assert.deepEqual(sent, ["shot: a cat", "shot: a big cat"])
    await landed()
    assert.deepEqual(sent.slice(2), ["import ref", "shot: a big cat <ref>", "render shot"])
  })

  it("is called what its name field says when a render is pressed with the field still open", async () => {
    placer.add([picture("pic.png")], { x: 0, y: 500 })
    await settled()
    store.draft("pic", "a lamp")
    await landed()
    assert.deepEqual(sent, [])
    store.run("shot")
    await settled(150)
    assert.deepEqual([sent, names()], [["import a_lamp", "render shot"], ["a_lamp", "shot"]])
  })

  it("renders nothing without it when it can't be saved, and no card names it", async () => {
    await drop("shot")
    store.run("shot")
    refusal = new ApiError(507, { kind: "capacity", code: "disk_full", message: "The disk is full" })
    await landed()
    assert.deepEqual([sent, prompt(), names()], [["shot: a cat"], "a cat", ["shot"]])
    assert.equal(outbox.owed.get().count, 0)
  })

  it("says it as Calcifer called it", async () => {
    called = (name) => `${name}_2`
    await drop("shot")
    store.run("shot")
    await landed()
    assert.deepEqual([sent, prompt()], [["shot: a cat", "import ref", "shot: a cat <ref_2>", "render shot"], "a cat <ref_2>"])
  })

  it("says it so in words that waited behind the render too", async () => {
    called = (name) => `${name}_2`
    await drop("shot")
    store.run("shot")
    store.setField("shot", "prompt", "a dog <ref>")
    await landed()
    assert.deepEqual(sent.slice(1), ["import ref", "shot: a cat <ref_2>", "render shot", "shot: a dog <ref_2>"])
    refusal = new ApiError(507, { kind: "capacity", code: "disk_full", message: "The disk is full" })
    sent = []
    await drop("shot")
    store.run("shot")
    store.setField("shot", "prompt", "a bird <ref_2> <ref>")
    await landed()
    assert.deepEqual([sent, prompt(), names()], [["shot: a bird <ref_2>"], "a bird <ref_2>", ["ref_2", "shot"]])
  })

  it("follows a new name given meanwhile", async () => {
    await drop("shot")
    store.run("shot")
    store.setField("shot", "prompt", "a dog <ref>")
    store.acceptName("ref", "hero")
    store.draft("ref", "hero")
    store.acceptName("ref", "hero")
    assert.deepEqual([names(), prompt()], [["hero", "shot"], "a dog <hero>"])
    await landed()
    assert.deepEqual(sent.slice(1), ["import ref", "rename ref hero", "shot: a cat <hero>", "render shot", "shot: a dog <hero>"])
  })

  it("says another card by the name it was given meanwhile", async () => {
    open(hero, card("shot", "<hero> runs"))
    await drop()
    store.setField("shot", "refs", ["<hero>", "<ref>"])
    await settled()
    store.draft("hero", "boy")
    store.acceptName("hero", "boy")
    await landed()
    assert.deepEqual(sent, ['shot: ["<hero>"]', "rename hero boy", "import ref", 'shot: ["<boy>","<ref>"]'])
  })

  it("doesn't take another's box of that name for it", async () => {
    called = (name) => `${name}_2`
    await drop("shot")
    store.run("shot")
    const other = { ...hero, name: "ref" }
    store.applyRows({ ref: { x: 900, y: 0, w: 240 } }, 2)
    read([card("shot", "a cat"), other])
    await settled()
    assert.deepEqual([names(), prompt()], [["ref", "shot"], "a cat <ref>"])
    await landed()
    read([card("shot", "a cat <ref_2>"), other, { ...hero, name: "ref_2", sha256: "bb".repeat(32) }])
    await settled()
    assert.deepEqual([names(), prompt(), sent.slice(1)], [["ref", "ref_2", "shot"], "a cat <ref_2>", ["import ref", "shot: a cat <ref_2>", "render shot"]])
    assert.equal(store.get("ref").asset.sha256, hero.sha256)
  })

  it("makes one box of it, whatever's read before Calcifer answers", async () => {
    const answer = Promise.withResolvers()
    answered = answer.promise
    called = (name) => `${name}_2`
    await drop()
    await landed()
    const { createHash } = await import("node:crypto")
    const [file] = [...store.records.values()].filter(({ localName }) => localName === "ref")
    const sha256 = createHash("sha256").update(new Uint8Array(await store.files.get(file.asset.sha256).file.arrayBuffer())).digest("hex")
    const there = [card("shot", "a cat"), { ...hero, ...main, name: "ref_2", sha256, prefixes: [{ number: 1, prefix: "", main: { ...main, sha256 } }] }]
    store.applyRows({ ref_2: { x: 0, y: 500, w: 240 } }, 2)
    read(there)
    assert.deepEqual(names(), ["ref", "shot"])
    answer.resolve()
    await settled()
    read(there)
    assert.deepEqual(names(), ["ref_2", "shot"])
  })

  it("keeps no words waiting, but every render, and what's typed after one", async () => {
    open(hero, card("shot", "<hero> runs"), card("other", "<hero> sleeps"))
    await drop("shot")
    store.setField("other", "prompt", "<hero> eats")
    store.setField("hero", "description", "a boy")
    store.run("other")
    store.setField("other", "prompt", "<hero> drinks")
    await settled()
    assert.deepEqual(sent.splice(0), ["shot: <hero> runs", "other: <hero> eats", "hero: a boy"])
    await landed()
    assert.deepEqual(sent, ["import ref", "shot: <hero> runs <ref>", "render other", "other: <hero> drinks"])
  })

  it("renders with it where a text the card names does", async () => {
    open({ ...card("cast", undefined), kind: "text", tool: undefined, fields: { text: "the man", node_kind: "text" } }, card("shot", "a street, <cast>"))
    await drop()
    store.setField("cast", "text", "the man <ref>")
    store.run("shot")
    await landed()
    assert.deepEqual(sent, ["cast: the man", "import ref", "cast: the man <ref>", "render shot"])
  })

  it("never sends a render that's canceled meanwhile, and cancels another at once", async () => {
    open({ ...card("shot", "a cat"), making: [12] })
    await drop()
    store.run("shot")
    const { id: take } = optimisticTakesOf(store.get("shot"))[0]
    store.cancelTake("shot", { id: "take-of-12", run: 12 })
    await settled()
    assert.deepEqual(sent.splice(0), ["cancel run 12"])
    store.cancelTake("shot", { id: take })
    assert.equal(store.get("shot").render.kind, "quiet")
    store.run("shot")
    store.cancelRender("shot")
    await settled()
    assert.deepEqual(sent.splice(0), ["cancel shot"])
    await landed()
    assert.deepEqual([sent, optimisticTakesOf(store.get("shot"))], [["import ref"], []])
    await drop()
    store.run("shot")
    store.remove(["shot"])
    await landed()
    assert.deepEqual(sent, ["import ref", "import ref_2"], "nor one whose card is gone")
  })

  it("asks another tool for a take by the name a picture has then, and not without it", async () => {
    const retake = (prompt) => ({ with: { tool: "minimax-h3/retake", fields: { video: "<self.1>", prompt } }, asking: store.askingOf("shot", 1, "minimax-h3/retake") })
    called = (name) => `${name}_2`
    await drop()
    store.setAsking(store.askingOf("shot", 1, "minimax-h3/retake"), "shot", { prompt: "as in <ref>" })
    const typed = () => store.asking.get().get(store.askingOf("shot", 1, "minimax-h3/retake"))?.fields.prompt
    store.run("shot", retake("as in <ref>"))
    await settled()
    assert.deepEqual([sent, typed()], [[], "as in <ref>"], "it waits, and what's typed is kept")
    await landed()
    assert.deepEqual([sent, typed()], [["import ref", "render shot with minimax-h3/retake <self.1> as in <ref_2>"], undefined])
    // Its file can't be saved: nothing goes out without it, and the words are there to be asked with again.
    sent = []
    await drop()
    store.setAsking(store.askingOf("shot", 1, "minimax-h3/retake"), "shot", { prompt: "as in <ref> at night" })
    store.run("shot", retake("as in <ref> at night"))
    refusal = new ApiError(507, { kind: "capacity", code: "disk_full", message: "The disk is full" })
    await landed()
    assert.deepEqual([sent.filter((line) => line.startsWith("render")), String(typed()).includes("at night")], [[], true])
  })

  it("keeps what's typed for a take that Calcifer refuses, and lets it go with the box", async () => {
    const at = store.askingOf("shot", 1, "minimax-h3/retake")
    const typed = () => store.asking.get().get(at)?.fields.prompt
    store.setAsking(at, "shot", { prompt: "The lantern goes out" })
    assets = undefined
    client.render = async () => { throw new ApiError(409, { kind: "conflict", code: "render_plan_changed", message: "Changed" }) }
    store.run("shot", { with: { tool: "minimax-h3/retake", fields: { prompt: typed() } }, asking: at })
    await settled()
    assert.equal(typed(), "The lantern goes out")
    store.remove(["shot"])
    await settled()
    assert.equal(typed(), undefined)
  })

  it("keeps an upscale that's asked for before there's a machine, and asks for it once", async () => {
    machines = []
    store.run("shot", { with: { tool: "seedvr2/upscale", fields: { video: "<self.1>" }, of: "t1" } })
    await settled()
    assert.deepEqual(sent, [])
    machines = ["pod"]
    store.machineUp()
    store.machineUp()
    await settled()
    assert.deepEqual([sent, store.get("shot").ui.waiting], [["render shot with seedvr2/upscale <self.1>"], undefined])
  })

  it("sends what waits, and just that, to a new rental at its agreed price, which is asked for it", async () => {
    const calls = []
    client.renderQuote = async (_, names, on, { with: made }) => (calls.push(["quote", names, on, made]), null)
    client.render = async (_, names, on, __, { with: made, gpus, agreed }) => (calls.push(["render", names, on, made, gpus, agreed]), {})
    const agreed = { usd_micros_per_hour: 790_000 }
    for (const made of [
      { tool: "seedvr2/upscale", fields: { video: "<self.1>" }, of: "t1" },
      { tool: "minimax-h3/retake", fields: { video: "<self.1>" } },
    ]) {
      machines = []
      store.run("shot", { with: made })
      await settled()
      const { waiting } = store.get("shot").ui
      await store.renderQuote("shot", { on: "new:rtx-5090", gpus: 2 }, waiting)
      store.run("shot", { ...waiting, on: "new:rtx-5090", gpus: 2, agreed })
      machines = ["pod"]
      store.machineUp()
      await settled()
      assert.deepEqual(calls.splice(0), [["quote", ["shot"], "new:rtx-5090", made], ["render", ["shot"], ["new:rtx-5090"], made, 2, agreed]])
      assert.equal(store.get("shot").ui.waiting, undefined)
    }
    // One Calcifer holds: its own, not the box's.
    const up = { tool: "seedvr2/upscale", fields: {}, of: "a" }
    open({ ...card("shot", "a cat"), takes: [{ id: "b", run: 3 }], prefixes: [{ number: 1, id: "a", prefix: "aa", upscaling: [{ id: "up", queued: true, why: "No GPU", with: up }] }] })
    assert.deepEqual(store.held("shot"), { with: up })
  })

  it("opens a failed take's words again, but never over newer ones", async () => {
    const take = (number, more) => ({ number, id: `t${number}`, prefix: "aa", main: { ...hero, field: "image", output: "image", path: "x" }, ...more })
    open({ ...card("shot", "a cat"), prefixes: [take(1), { number: 2, id: "t2", prefix: "", with: "acme/trace", failure: { kind: "internal", code: "x", message: "No" } }], versions: 2 })
    const slot = { field: "image", type: "slot", accept: "image", required: true }, words = { field: "prompt", type: "prompt", required: true }
    const tool = (fields, field) => ({ id: "acme/trace", package: "acme", function: "trace", label: "Trace", makes: "image", fields, workflows: [{ function: "trace", makes: "image", keyword: "Trace", field, kinds: ["image"], on_take: true }] })
    const opened = async (fields) => {
      client.asset = async () => ({ versions: [{ number: 2, fields }] })
      await store.askAnew("shot", store.get("shot").asset.prefixes[1], { x: 0, y: 0 })
      return store.asking.get().get(store.askingOf("shot", 1, "acme/trace"))?.fields
    }
    store.tools.set(new Map([["acme/trace", tool([slot, words], "image")]]))
    assert.deepEqual(await opened({ image: "<self.1>", prompt: "in ink", seed: 7 }), { prompt: "in ink" })
    assert.equal(store.acting.get().number, 1)
    store.setAsking(store.askingOf("shot", 1, "acme/trace"), "shot", { prompt: "in charcoal" })
    assert.deepEqual(await opened({ image: "<self.1>", prompt: "in ink" }), { prompt: "in charcoal" })
    // One that has the take in its words.
    store.setAsking(store.askingOf("shot", 1, "acme/trace"), "shot")
    store.tools.set(new Map([["acme/trace", tool([words], "prompt")]]))
    assert.deepEqual(await opened({ prompt: "<self.1> in ink" }), { prompt: "in ink" })
  })

  it("keeps what a cancelled retake was asked with, and sends nothing by itself", async () => {
    const tool = { id: "minimax-h3/retake", package: "minimax-h3", function: "retake", label: "Retake", makes: "video", fields: [{ field: "video", type: "slot", accept: "video", required: true }, { field: "prompt", type: "prompt" }], workflows: [{ function: "retake", makes: "video", keyword: "Retake", field: "video", kinds: ["video"], on_take: true }] }
    const making = { tool: tool.id, fields: { video: "<self.1>", prompt: "The lantern goes out" } }
    open({ ...card("shot", "a cat"), kind: "video", prefixes: [{ number: 1, id: "a", prefix: "aa" }], takes: [{ id: "one", run: 12, with: making }], making: [12] })
    store.tools.set(new Map([[tool.id, tool]]))
    store.cancelRender("shot")
    await settled()
    assert.deepEqual(sent.splice(0), ["cancel shot"])
    assert.deepEqual(store.asking.get().get(store.askingOf("shot", 1, tool.id))?.fields, { prompt: "The lantern goes out" })
  })

  it("Retry on a timeline makes the shots its button names, and nothing on its own", async () => {
    const opened = []
    open({ ...card("film", "a mill"), kind: "video", will_make: { video: { shots: ["s1", "s2"] }, shots: {} } }, card("shot", "a cat"))
    store.ports.openHere = (name) => opened.push(name)
    store.retry("film")
    await settled()
    assert.deepEqual([sent, opened], [[], ["film"]], "nothing says what failed: the timeline, a shot or the box's own render")
    machines = []
    store.retry("film", { videoMakes: ["s1", "s2"] })
    await settled()
    assert.deepEqual(sent, [])
    machines = ["m"]
    store.machineUp()
    await settled()
    store.retry("shot")
    await settled()
    assert.deepEqual(sent, ["render film making s1,s2", "render shot"])
  })

  describe("whatever is pressed to start a run", () => {
    const turn = { id: "a1", number: 1, asked: { text: "hi" } }
    const asks = { call: "c1", what: "render shot", takes: { shot: 1 } }
    const render = "render shot"
    for (const [what, press, goes] of [
      ["Render", () => store.run("shot"), render],
      ["Render on a rented machine", () => store.run("shot", { on: "new:l4", gpus: 1, agreed: {} }), render],
      ["Render of a part of a film", () => store.run("film", { videoSpan: "s1" }), "render film"],
      ["Render of a Character's Look", () => store.run("hero", { characterLook: "default", take: "t1" }), "render hero"],
      ["Retry", () => store.retry("shot"), render],
      ["a film being joined", () => store.join("film"), "render film"],
      ["a machine that comes up", () => { machines = []; store.run("shot"); machines = ["m"]; store.machineUp() }, render],
      ["Send", () => store.ask("talk", "hi", undefined), "render talk: hi"],
      ["Answer again", () => store.askAgain("talk", turn), "render talk: hi"],
      ["Return", () => store.ask("talk", "", turn, undefined, [{ call: "c1", output: "3" }]), "render talk:  from <talk.1>"],
      ["yes to what a chat asks", () => store.sayToChat("talk", { say: "agree", answer: "a1", asked: asks, on: [] }), "talk: agree a1"],
      ["Go on", () => store.sayToChat("talk", { say: "go_on", answer: "a1", on: [] }), "talk: go_on a1"],
    ])
      it(`${what} waits for it`, async () => {
        open(card("shot", "a cat"), hero, { ...hero, name: "film", kind: "video", timeline: { fps: 24, tracks: [{ clips: [] }] } }, { ...card("talk", ""), kind: "text", tool: chat.id, fields: { prompt: "", node_kind: "text" } })
        await drop()
        press()
        await settled()
        assert.deepEqual(sent, [])
        await landed()
        assert.deepEqual(sent, ["import ref", goes])
      })

    it("but a no to a chat doesn't, and Stop takes back a yes", async () => {
      open({ ...card("talk", ""), kind: "text", tool: chat.id, fields: { prompt: "", node_kind: "text" } })
      await drop()
      const yes = store.sayToChat("talk", { say: "agree", answer: "a1", asked: asks, on: [] })
      assert.equal(store.get("talk").ui.saying, "a1")
      await store.stopWork("a1")
      assert.deepEqual([await yes, store.get("talk").ui.saying], [undefined, undefined])
      await store.sayToChat("talk", { say: "refuse", answer: "a2", call: "c2" })
      await landed()
      assert.deepEqual(sent, ["cancel a1", "talk: refuse a2", "import ref"])
    })

    it("and Stop goes after a yes that's on its way already", async () => {
      open({ ...card("talk", ""), kind: "text", tool: chat.id, fields: { prompt: "", node_kind: "text" } })
      worked = Promise.withResolvers()
      const yes = store.sayToChat("talk", { say: "agree", answer: "a1", asked: asks, on: [] })
      await settled()
      const stopped = store.stopWork("a1")
      await settled()
      assert.deepEqual(sent, [])
      worked.resolve()
      await Promise.all([yes, stopped])
      assert.deepEqual(sent, ["talk: agree a1", "cancel a1"])
    })

    it("and what's taken back while Calcifer is away isn't sent when it's back, only the cancel", async () => {
      open(card("shot", "a cat"), { ...card("talk", ""), kind: "text", tool: chat.id, fields: { prompt: "", node_kind: "text" } })
      away = true
      void store.sayToChat("talk", { say: "agree", answer: "a1", asked: asks, on: [] })
      await settled()
      void store.stopWork("a1")
      await settled()
      assert.equal(store.get("talk").ui.saying, undefined)
      store.run("shot")
      await settled()
      const [{ id: take }] = optimisticTakesOf(store.get("shot"))
      store.cancelTake("shot", { id: take })
      away = false
      outbox.back()
      await settled(300)
      assert.deepEqual([sent, optimisticTakesOf(store.get("shot"))], [["cancel a1", `cancel ${take}`], []])
    })

    it("and a yes that Calcifer asks again for is said, also when the chat is opened later", async () => {
      open({ ...card("talk", ""), kind: "text", tool: chat.id, fields: { prompt: "", node_kind: "text" } })
      asked = [{ answer: "a1", asks: { ...asks, what: "render shot twice" } }]
      await store.sayToChat("talk", { say: "agree", answer: "a1", asked: asks, on: [] })
      assert.equal(store.get("talk").ui.asksAgain, "c1")
      asked = []
      await store.sayToChat("talk", { say: "agree", answer: "a1", asked: asks, on: [] })
      assert.equal(store.get("talk").ui.asksAgain, undefined)
    })
  })

  it("leaves a name being typed alone when a machine comes up", async () => {
    placer.add([picture("pic.png")], { x: 0, y: 500 })
    await settled()
    store.draft("pic", "a la")
    machines = []
    store.run("shot")
    assert.equal(store.get("a_la")?.ui.draftName, undefined, "pressing Render takes it as it stands")
    placer.add([picture("pic.png")], { x: 0, y: 900 })
    await settled()
    store.draft("pic", "a lam")
    machines = ["m"]
    store.machineUp()
    assert.equal(store.get("pic").ui.draftName, "a lam")
    store.acceptName("pic", "a lamp")
    await landed()
  })

  it("never takes one file for another, whatever Calcifer calls them", async () => {
    called = (name) => (name === "ref" ? "ref_2" : "ref_3")
    placer.add([picture("ref.png"), picture("ref.png")], { x: 0, y: 500 }, { placed: (names) => store.takeInto("shot", names) })
    await settled()
    assert.equal(prompt(), "a cat <ref> <ref_2>")
    store.run("shot")
    await landed()
    await landed()
    assert.deepEqual([prompt(), names()], ["a cat <ref_2> <ref_3>", ["ref_2", "ref_3", "shot"]])
    assert.equal(sent.filter((line) => /^shot|^render/.test(line)).slice(-2).join("; "), "shot: a cat <ref_2> <ref_3>; render shot")
  })

  describe("a chat's question", () => {
    const typed = () => store.valueOf("talk", "prompt")
    const ask = async (words, on = ["m"]) => {
      open({ ...card("talk", ""), kind: "text", tool: chat.id, fields: { prompt: "", node_kind: "text" } }, { ...hero, name: "clip" })
      await drop()
      store.setDraft("talk", "prompt", "")
      machines = on
      store.ask("talk", words, undefined)
      await settled()
      assert.deepEqual(sent.filter((line) => line.startsWith("render")), [])
    }
    it("goes with its picture, by the name it has then", async () => {
      await ask("what's this? <ref>")
      called = (name) => `${name}_2`
      await landed()
      assert.deepEqual([sent.at(-1), store.get("talk").ui.chat.sent.map(({ asked }) => asked.text)], ["render talk: what's this? <ref_2>", ["what's this? <ref_2>"]])
    })
    it("is asked so too, or is back, where it waits for a computer to be picked", async () => {
      for (const [saved, waits, back] of [[true, "what's this? <ref_2>", ""], [false, undefined, "what's this?"]]) {
        await ask("what's this? <ref>", [])
        called = (name) => `${name}_2`
        if (!saved) refusal = new ApiError(507, { kind: "capacity", code: "disk_full", message: "The disk is full" })
        await landed()
        assert.deepEqual([store.get("talk").ui.waiting?.question, typed()], [waits, back])
        await store.save("talk")
      }
    })
    it("is back where it was written when a file isn't saved", async () => {
      await ask("what's this? <ref> <clip>")
      store.setDraft("talk", "prompt", "and that?")
      refusal = new ApiError(507, { kind: "capacity", code: "disk_full", message: "The disk is full" })
      await landed()
      assert.deepEqual([typed(), sent.filter((line) => line.startsWith("render")), store.get("talk").ui.chat.sent], ["what's this? <clip>\n\nand that?", [], []])
      await store.save("talk")
    })
  })

  it("goes on from a video's take that's still on its way, by the number it gets", async () => {
    open({ ...hero, name: "clip" }, card("shot", "a cat"))
    const upload = Promise.withResolvers()
    store.dropVersion(store.get("clip").id, "two.png", { output: "image", field: "image", width: 64, height: 64 }, { file: {} }, async () => (await upload.promise, `sha256:${"cc".repeat(32)}`))
    store.run("shot", { pickup: { take: "<clip.2>", out_frame: 0 } })
    await settled()
    assert.deepEqual(sent, [])
    upload.resolve()
    await settled()
    assert.deepEqual(sent, ["add to clip", "render shot from <clip.3>"])
  })

  it("leaves its name out of what a page that goes says last", async () => {
    const kept = () => Object.values(JSON.parse([...sessionStorage.held.values()].at(-1) ?? "{}")).map(({ name, body }) => `${name}: ${Object.values({ ...body.fields, ...body.typed?.to })}`)
    await drop("shot")
    assert.deepEqual(kept(), [])
    store.setDraft("shot", "prompt", "a big cat <ref>")
    assert.deepEqual(kept(), ["shot: a big cat"])
    listeners.pagehide.at(-1)()
    await settled()
    assert.deepEqual(sent, ["shot: a cat", "shot: a big cat"])
  })

  it("lets what was typed after a waiting render go when the project closes", async () => {
    await drop("shot")
    store.run("shot")
    store.setDraft("shot", "prompt", "a dog <ref>")
    await store.prepareClose()
    await settled()
    assert.deepEqual(sent, ["shot: a cat", "shot: a dog"])
    await landed()
    assert.deepEqual(sent.slice(2), ["import ref", "shot: a dog <ref>"])
  })

  it("still says it after an Undo of what was typed since", async () => {
    await drop("shot")
    store.focusedName.set("shot")
    store.setField("shot", "prompt", "a dog <ref>")
    await settled()
    store.undo()
    await settled()
    assert.equal(prompt(), "a cat <ref>")
    await landed()
    assert.equal(sent.at(-1), "shot: a cat <ref>")
  })

  describe("a draft left meanwhile", () => {
    const left = async () => {
      open({ ...hero, name: "shot", tool: tool.id, fields: { prompt: "a cat", node_kind: "image" } })
      store.openDraft("shot")
      await drop()
      store.setField("shot", "prompt", "a big cat <ref>")
      store.newDraftTake("shot")
      store.setField("shot", "prompt", "a dog")
      await settled()
    }
    const said = () => [...drafts.values()].map(({ fields, active }) => (active ? "the box's" : fields.prompt)).sort()
    const here = () => store.draftStateOf("shot").drafts.map(({ fields }) => fields.prompt).sort()

    it("is kept without its name until it's there", async () => {
      await left()
      assert.deepEqual(said(), ["a big cat", "the box's"])
      assert.deepEqual(here(), ["a big cat <ref>", "a dog"])
      await landed()
      assert.deepEqual(said(), ["a big cat <ref>", "the box's"])
      assert.deepEqual(here(), ["a big cat <ref>", "a dog"])
    })
    it("says it as Calcifer called it", async () => {
      await left()
      called = (name) => `${name}_2`
      await landed()
      assert.deepEqual(said(), ["a big cat <ref_2>", "the box's"])
      assert.deepEqual(here(), ["a big cat <ref_2>", "a dog"])
    })
    it("doesn't say it when it never came", async () => {
      await left()
      refusal = new ApiError(507, { kind: "unavailable", code: "disk_full", message: "The disk is full." })
      await landed()
      assert.deepEqual(said(), ["a big cat", "the box's"])
      assert.deepEqual(here(), ["a big cat", "a dog"])
    })
    it("keeps its name when it's opened again meanwhile", async () => {
      await left()
      store.selectDraftTake("shot", store.draftStateOf("shot").drafts.find(({ fields }) => fields.prompt !== "a dog").id)
      assert.equal(prompt(), "a big cat <ref>")
      await landed()
      assert.equal(sent.findLast((line) => line.startsWith("shot:")), "shot: a big cat <ref>")
      assert.deepEqual(here(), ["a big cat <ref>", "a dog"])
    })
  })

  it("leaves a Character whole without a photo that's on its way", async () => {
    const character = { raws: ["<hero>"], rawPins: [null], looks: [{ id: "default", name: "Default", prompt: "", takes: [] }] }
    open(hero, { ...card("shot"), tool: undefined, fields: { character, node_kind: "image" } })
    await drop()
    addPhotos(store, store.get("shot").id, ["ref"])
    await settled()
    assert.deepEqual(store.valueOf("shot", "character").raws, ["<hero>", "<ref>"])
    const kept = () => characterOf(JSON.parse(sent.findLast((line) => line.startsWith("shot:")).slice("shot: ".length)))
    if (sent.some((line) => line.startsWith("shot:"))) assert.deepEqual(kept().raws, ["<hero>"])
    await landed()
    assert.deepEqual([kept().raws, kept().rawPins], [["<hero>", "<ref>"], [null, null]])
  })
  it("still says it of a card deleted and brought back", async () => {
    await drop("shot")
    store.remove(["shot"])
    await settled()
    assert.deepEqual(names(), ["ref"])
    store.undo()
    await settled()
    read([card("shot", "a cat")])
    await settled()
    assert.equal(prompt(), "a cat <ref>")
    await landed()
    assert.equal(sent.at(-1), "shot: a cat <ref>")
  })

  it("takes back a mention nothing else went with, and then the file", async () => {
    open({ ...card("shot"), fields: { node_kind: "image" } })
    await drop("shot")
    assert.equal(prompt(), "<ref>")
    store.focusedName.set("shot")
    store.undo()
    await settled()
    assert.deepEqual([prompt() || "", names(), sent], ["", ["ref", "shot"], ["shot: null"]])
    store.focusedName.set(null)
    store.undo()
    await settled()
    assert.deepEqual([names(), outbox.owed.get().count, store.history.nextUndo()], [["shot"], 0, undefined])
  })

  it("makes a card of it at once, and gives it the file later", async () => {
    await drop()
    const box = placer.addTool(tool, { x: 600, y: 0 }, { prompt: "<ref>" })
    store.setField(box, "prompt", "<ref> at sea")
    await settled()
    assert.deepEqual(sent, [`new ${box}: `, `${box}: at sea`])
    await landed()
    assert.deepEqual(sent.slice(2), ["import ref", `${box}: <ref> at sea`])
  })

  it("keeps an edit of a timeline that shows it, but for its clip", async () => {
    await drop()
    const cut = (...clips) => ({ timeline: { tracks: [{ clips: clips.map((clip) => ({ clip })) }] } })
    await store.patchInTurn("shot", cut("<hero>", "<ref>"))
    await store.patchInTurn("shot", cut("<ref>", "<hero>"))
    const said = (...clips) => `shot: ${JSON.stringify(cut(...clips).timeline)}`
    assert.deepEqual(sent, [said("<hero>"), said("<hero>")])
    await landed()
    assert.deepEqual(sent.slice(2), ["import ref", said("<ref>", "<hero>")])
  })

  /** The cut of `shot` with `clips`. */
  const cut = (...clips) => ({ tracks: [{ clips: clips.map((clip) => (typeof clip === "string" ? { clip } : clip)) }] })
  /** `shot` as an Edit that says `<hero>`, a file dropped into it, and Calcifer that merges each save by its heads, as it does. */
  const editing = async () => {
    const states = [{ heads: "s0", timeline: cut("<hero>") }]
    const last = () => states.at(-1)
    open({ ...card("shot"), fields: { node_kind: "video", timeline: cut("<hero>") } })
    const readBack = () => {
      store.applyState({ id, assets: [{ ...card("shot"), fields: { node_kind: "video", timeline: last().timeline }, etag: last().heads }], entities: [], seq: ++revision, heads: [last().heads] })
    }
    const save = (timeline) => { if (!same(timeline, last().timeline)) states.push({ heads: `s${states.length}`, timeline }) }
    client.patchAsset = async (_, __, { fields, made_on }) => {
      const was = last().heads, then = states.find(({ heads }) => heads === made_on?.timeline?.[0])
      if ("timeline" in fields) save(then ? mergeValue(() => false, "timeline", then.timeline, fields.timeline, last().timeline) : fields.timeline)
      return { etag: last().heads, was, fields: { timeline: last().timeline }, heads: [last().heads] }
    }
    readBack()
    await drop()
    // As the editor does it (VideoEditor.tsx): what a draft was drawn from, until the box is read.
    let drawn = null
    const commit = async (timeline) => {
      drawn ??= store.drawnFrom("shot", "timeline")
      await store.patchInTurn("shot", { timeline }, { timeline: drawn })
      drawn = timeline
    }
    return { commit, save, readBack, clips: () => last().timeline.tracks[0].clips, letGo: () => { drawn = null } }
  }

  for (const [does, next, both] of [
    ["trimmed", cut("<hero>", { clip: "<ref>", out: 40 }), [{ clip: "<hero>" }, { clip: "<ref>", out: 40 }, { clip: "<theirs>" }]],
    ["taken out", cut("<hero>"), [{ clip: "<hero>" }, { clip: "<theirs>" }]],
    ["moved", cut("<ref>", "<hero>"), null],
  ]) {
    it(`has a new clip that's ${does} before and after its file is there, once and as the person left it`, async () => {
      for (const when of ["coming", "there", "read"]) {
        const { commit, readBack, clips, letGo } = await editing()
        await commit(cut("<hero>", "<ref>"))
        if (when !== "coming") await landed()
        if (when === "read") { readBack(); letGo() }
        await commit(next)
        await landed()
        assert.deepEqual(clips(), next.tracks[0].clips, when)
      }
      if (!both) return
      // Another writer adds a clip while the file is coming.
      const { commit, save, clips } = await editing()
      await commit(cut("<hero>", "<ref>"))
      save(cut("<hero>", "<theirs>"))
      await commit(next)
      await landed()
      assert.deepEqual(clips(), both)
    })
  }

  it("leaves another writer's clip as the page goes while a file is still coming", async () => {
    const { commit, save, clips } = await editing()
    await commit(cut("<hero>", "<ref>"))
    save(cut("<hero>", "<theirs>"))
    await commit(cut({ clip: "<hero>", out: 50 }, "<ref>"))
    await commit(cut({ clip: "<hero>", out: 40 }, "<ref>"))
    assert.deepEqual(clips(), [{ clip: "<hero>", out: 40 }, { clip: "<theirs>" }])
    store.leaving()
    await settled()
    assert.deepEqual(clips(), [{ clip: "<hero>", out: 40 }, { clip: "<theirs>" }])
  })

  it("shows a cut whole while its files come one by one", async () => {
    placer.add([picture("one.png"), picture("two.png")], { x: 0, y: 500 })
    await settled()
    const cut = { timeline: { tracks: [{ clips: [{ clip: "<one>" }, { clip: "<two>" }] }] } }
    await store.patchInTurn("shot", cut)
    for (let i = 0; i < 2; i++) {
      uploads[i].resolve()
      await settled()
      assert.deepEqual(sentFieldsOf(store.get("shot")), cut)
    }
    assert.match(sent.at(-1), /<one>.*<two>/)
  })

  it("shows a cut with a new shot until a row that has it", async () => {
    read(assets)
    const before = revision
    const shot = placer.addTool(tool, { x: 600, y: 0 }, {})
    const cut = { timeline: { tracks: [{ clips: [{ clip: `<${shot}>` }] }] } }
    await store.patchInTurn("shot", cut)
    await settled()
    assert.equal(sent.at(-1), `shot: ${JSON.stringify(cut.timeline)}`)
    // Sent before Calcifer had the cut, and here after its answer.
    const news = (list, seqOf) => store.applyState({ id, assets: list, entities: [], seq: before, seqOf, heads: ["other"] })
    news(assets.map((asset) => ({ ...asset, etag: "measured" })), { ref: ++revision })
    assert.deepEqual(sentFieldsOf(store.get("shot"))?.timeline, cut.timeline)
    news(assets.map((asset) => (asset.name === "shot" ? { ...asset, etag: "new", fields: { ...asset.fields, ...cut } } : asset)), { shot: ++revision })
    assert.equal(sentFieldsOf(store.get("shot")), undefined)
  })

  it("shows what was sent of a card until a row that has it", async () => {
    read(assets)
    const before = revision
    store.setFields("shot", { prompt: "a dog" })
    await settled()
    const news = (list, seqOf) => store.applyState({ id, assets: list, entities: [], seq: before, seqOf, heads: ["other"] })
    news(assets, { ref: ++revision })
    assert.equal(prompt(), "a dog")
    // Sent before Calcifer had the words, and here after its answer.
    news(assets.map((asset) => ({ ...asset, etag: "measured" })))
    assert.equal(prompt(), "a dog")
    // Another writer's, told by the stream alone: it's newer than the save, so it has that.
    news(assets.map((asset) => (asset.name === "shot" ? { ...asset, etag: "new", fields: { ...asset.fields, prompt: "a cat" } } : asset)), { shot: ++revision })
    assert.equal(prompt(), "a cat")
  })

  it("keeps optimistic showAs isolated between Focus (node-local) and Canvas free-roam Undo", async () => {
    const pos = () => {
      const p = store.get("shot")?.pose
      return p?.kind === "moving" ? p.target : p?.kind === "synced" ? p.card : undefined
    }
    // 1. Focus edit at x=0, then canvas move to x=300, then Focus Undo -> x must stay 300!
    store.focusedName.set("shot")
    store.setField("shot", "prompt", "a fox")
    await settled()
    assert.equal(prompt(), "a fox")

    store.focusedName.set(null)
    store.dragStopped([{ id: "shot", data: { name: "shot" }, position: { x: 300, y: 120 }, bounds: { x: 300, y: 120, w: 240, h: 180 } }])
    await settled()
    assert.equal(pos()?.x, 300)

    store.focusedName.set("shot")
    store.undo()
    assert.equal(prompt(), "a cat", "Focus Undo reverts node-local prompt optimistically")
    assert.equal(pos()?.x, 300, "Focus Undo must never jump canvas card pose back to stale pre-move row")
    assert.equal(store.serverRows?.get("shot")?.x, 300, "Focus Undo must never overwrite serverRows")
    await settled()

    // 2. Canvas Undo after a Focus edit -> prompt must stay intact while x reverts to 0!
    store.setField("shot", "prompt", "a wolf")
    await settled()
    assert.equal(prompt(), "a wolf")

    store.focusedName.set(null)
    store.undo()
    assert.equal(pos()?.x, 0, "Canvas Undo reverts card move back to x=0")
    assert.equal(prompt(), "a wolf", "Canvas Undo must never clobber node-local prompt optimistically")
    await settled()
  })

  it("dragging a corner back to the same aspect ratio leaves no empty undo step", async () => {
    open({ ...card("film"), kind: "video", tool: "cozy/edit", fields: { node_kind: "video", aspect_ratio: "16:9" } })
    const control = { field: "aspect_ratio", type: "enum" }
    store.focusedName.set("film")
    const scope = store.activeHistoryScope()
    store.setShape("film", control, undefined, "16:9")
    await settled()
    assert.equal(store.history.nextUndo(scope), undefined, "no-op corner drag creates no undo step")
    store.setShape("film", control, undefined, "9:16")
    await settled()
    assert.equal(store.valueOf("film", "aspect_ratio"), "9:16")
    assert.equal(store.history.nextUndo(scope)?.words, "Reshaped film")
    store.undo()
    await settled()
    assert.equal(store.valueOf("film", "aspect_ratio"), "16:9")
  })
})

describe("The assets beside a Timeline", () => {
  const one = (name, field, words, more) => ({ name, shown: { field }, words: `${name} ${words}`.toLowerCase(), at: 0, x: 0, y: 0, used: 0, ...more })
  const all = [
    one("Ferry", "video", "A small blue boat comes in", { at: 1, y: 300, used: 2 }),
    one("Pier 10", "image", "Wood and rope", { at: 3, y: 0, x: 50 }),
    one("Pier 9", "image", "", { at: 2, y: 0, x: 0 }),
  ]
  const every = { order: "newest", noVideos: false, noPictures: false, unused: false, width: 268 }
  const names = async (typed, view) => (await vite.ssrLoadModule("/src/canvas/timeline/AssetsPanel.tsx")).listed(all, typed, { ...every, ...view }).map(({ name }) => name)
  it("are found by their names and by the words they were made from", async () => {
    assert.deepEqual(await names("boat"), ["Ferry"])
    assert.deepEqual(await names("rope pier"), ["Pier 10"])
    assert.deepEqual(await names("castle"), [])
  })
  it("are listed newest first, by name or as on the canvas, without what's left out", async () => {
    assert.deepEqual(await names(""), ["Pier 10", "Pier 9", "Ferry"])
    assert.deepEqual(await names("", { order: "name" }), ["Ferry", "Pier 9", "Pier 10"])
    assert.deepEqual(await names("", { order: "canvas" }), ["Pier 9", "Pier 10", "Ferry"])
    assert.deepEqual(await names("", { noPictures: true }), ["Ferry"])
    assert.deepEqual(await names("", { unused: true }), ["Pier 10", "Pier 9"])
  })
})

describe("The film of a Timeline", () => {
  const of = (...clips) => ({ tracks: [{ clips: clips.map((clip) => (clip.startsWith("!") ? { clip: "<x>", missing: clip.slice(1) } : { clip: "<x>", sha256: clip })) }] })
  const asset = (now, made, more) => ({ standing: "current", timeline: of(...now), prefixes: made ? [{ number: 1, main: {}, timeline: of("old") }, { number: 2, main: {}, timeline: of(...made) }, { number: 3, timeline: of("failed") }] : [], ...more })
  const owed = async (...args) => (await vite.ssrLoadModule("/src/canvas/timeline/model.ts")).filmOwed(asset(...args))
  it("is owed once a clip has a file its newest film is without", async () => {
    assert.equal(await owed(["a", "!no version yet"], ["a", "!no version yet"]), "")
    assert.equal(await owed(["a", "b"], ["a", "!no version yet"]), "a b")
    assert.equal(await owed(["a"], undefined), "a")
    assert.equal(await owed(["!no version yet"], undefined), "")
  })
  it("isn't owed while it's made, nor for a file that couldn't be read", async () => {
    assert.equal(await owed(["a", "b"], ["a", "!no version yet"], { standing: "making" }), "")
    assert.equal(await owed(["a", "b"], ["a", "!damaged"]), "")
  })
})

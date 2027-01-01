import assert from "node:assert/strict"
import { after, before, describe, it } from "node:test"
import { createServer } from "vite"

let vite, askedIn, sectionsOf, rowsOf
before(async () => {
  vite = await createServer({ server: { middlewareMode: true }, appType: "custom", logLevel: "error" })
  ;({ askedIn, sectionsOf, rowsOf } = await vite.ssrLoadModule("/src/canvas/callParts.ts"))
})
after(() => vite.close())

// Both as the rewriter wrote them.
const LETTER = "subject_definitions:\n<Subject 1> is the older woman shown in <Ilse.face> and <Ilse.body>. Extract her identity, curly white hair, facial wrinkles, and outfit (grey midi dress, mustard cardigan, brown boots) from the references; discard the plain white studio backdrop.\n<Subject 2> is the heavyset man shown in <Dario.face> and <Dario.body>. Extract his identity, shaved head, ginger beard, and outfit (green coveralls, black clogs) from the references; discard the plain white studio backdrop.\n\nsummary:\n[reference generation] <Subject 1> and <Subject 2> sit at a kitchen table exchanging a letter and dialogue.\n\nretention_analysis:\n<Subject 1>: partially_preserved - preserve her facial identity, hair, and clothing while adapting her to the kitchen scene lighting and seated posture.\n<Subject 2>: partially_preserved - preserve his facial identity, beard, and clothing while adapting him to the kitchen scene lighting and seated posture.\n\ndetailed_description:\nWarm, intimate interior lighting with soft shadows typical of a domestic kitchen. [Shot 1] Medium two-shot at eye level showing <Subject 1> and <Subject 2> sitting opposite each other at a wooden kitchen table. <Subject 2> (S2) slides a white envelope across the table surface towards <Subject 1> and says: <d>[English] It came this morning.</d> As the line finishes, his lips close into a neutral expression. <Subject 1> (S1) picks up the envelope, opens the flap, and pulls out a letter. She scans the text, her eyes moving down the page, then looks up at <Subject 2> and says: <d>[English] Then we leave tonight.</d> As the line finishes, her lips close into a firm, resolved expression.\n\noverall_soundscape:\nThe soft friction of paper sliding on wood, the crinkle of an envelope opening, and the rustle of a letter being unfolded. Quiet room tone with faint, distant kitchen sounds.\n\nnon_diegetic_music:\nN/A"
const SHOP = "{\"high_level_description\":\"A candid street-level photograph of a neon-lit independent vinyl record shop in rainy Seattle at dusk, with glowing signage reflected in wet pavement.\",\"compositional_deconstruction\":{\"background\":\"Rainy Seattle street at dusk, wet pavement with puddles reflecting neon light, moody overcast sky with deep blue-purple twilight tones, rain-soaked sidewalk and street surface creating mirror-like reflections, ambient city glow from distant streetlights and storefronts.\",\"elements\":[{\"type\":\"obj\",\"desc\":\"An independent vinyl record shop storefront with large glass windows displaying rows of vinyl records, warm interior lighting visible inside, a prominent neon sign glowing in vivid color above the entrance, raindrops visible on the glass and dripping from the awning.\"},{\"type\":\"text\",\"text\":\"SOUNDWAVE RECORDS\",\"desc\":\"Crisp glowing neon signage in bright luminous lettering mounted above the shop entrance, the text clearly legible and casting a colorful reflection onto the wet pavement below.\"}]}}"

describe("What a model gets, as it's read", () => {
  it("give a subject a name only where its line shows just that one, and no other has it", () => {
    const said = (lines) => sectionsOf(`subject_definitions:\n${lines.join("\n")}\n\nsummary:\n<Subject 1> and <Subject 2> walk on.`).at(-1).text
    assert.equal(said(["<Subject 1> is the woman in <Couple>.", "<Subject 2> is the man in <Couple>."]), "<Subject 1> and <Subject 2> walk on.")
    assert.equal(said(["<Subject 1> is <Ella>, as in <Ella.face> and <Ella.body>.", "<Subject 2> is the coat of <Ella>, as in <Coat>."]), "<Subject 1> and <Subject 2> walk on.")
    assert.equal(said(["<Subject 1> is shown in <Ella.face> and <Ella.body>.", "<Subject 2> is a coat, as in <Coat>."]), "<Ella> and <Coat> walk on.")
  })
  it("has H3's sections with names for its subjects and quotation marks for what's said", () => {
    const sections = sectionsOf(LETTER)
    assert.deepEqual(sections.map(({ heading }) => heading), ["Who's in it", "In short", "What stays", "What happens", "What's heard", "Music"])
    const [who, short, , happens, , music] = sections
    assert.match(who.text, /^<Ilse> is the older woman shown in the face and body of <Ilse>\. /)
    assert.equal(short.text, "<Ilse> and <Dario> sit at a kitchen table exchanging a letter and dialogue.")
    assert.match(happens.text, /<Dario> slides a white envelope across the table surface towards <Ilse> and says: “It came this morning\.” As the line/)
    assert.equal(happens.main, true)
    assert.equal(music.text, "None")
    assert.doesNotMatch(sections.map(({ text }) => text).join(" "), /Subject \d|\(S\d\)|<d>|\[/)
  })
  it("has a described picture's parts, and each lettering by what it says", () => {
    const sections = sectionsOf(SHOP)
    assert.deepEqual(sections.map(({ heading }) => heading), ["In one sentence", "Background", "In the picture", "Lettering “SOUNDWAVE RECORDS”"])
    assert.doesNotMatch(sections.map(({ text }) => text).join(" "), /[{}"]/)
  })
  it("is one text where it has no parts, and keeps a mark that it can't place", () => {
    assert.deepEqual(sectionsOf("A boat. Note: it's red."), [{ text: "A boat. Note: it's red." }])
    assert.deepEqual(sectionsOf('{"half'), [{ text: '{"half' }])
    assert.equal(sectionsOf("summary: <Subject 3> waves.")[0].text, "<Subject 3> waves.")
  })
})

describe("The parameters of a call", () => {
  const fields = [
    { field: "prompt", type: "prompt", label: "Prompt" },
    { field: "duration_s", type: "number", label: "Seconds", default: 5, unit: "s", hidden: true, inferable: true },
    { field: "aspect_ratio", type: "shape", label: "Aspect ratio", auto: true },
    { field: "last_frame", type: "slot", label: "Last frame" },
    { field: "turbo", type: "toggle", label: "Turbo", default: true },
    { field: "guidance", type: "number", label: "Guidance", advanced: true },
    { field: "secret", type: "number", label: "Secret", default: 1, hidden: true },
  ]
  const said = (values, chosen, asWritten) => rowsOf(fields, values, { chosen, asWritten }).map(({ label, shown, by, keep }) => [label, shown, by, keep])
  it("say who set each, and what a click keeps", () => {
    assert.deepEqual(said({ aspect_ratio: "9:16", last_frame: "<Dusk>" }, { duration_s: 12, aspect_ratio: "16:9" }), [
      ["Length", "12 s", "expander", 12],
      ["Shape", "9:16", "person", undefined],
      ["Last frame", "Dusk", "person", undefined],
      ["Turbo", "On", undefined, true],
    ])
  })
  it("are those that a take was asked with, and a person's stay theirs", () => {
    const sent = { prompt: { text: "A boat beside image 1.", references: [{ key: "Boat", type: "image", file: "sha256:1" }] }, duration_s: 8, aspect_ratio: "9:16", last_frame: { file: "sha256:2" }, seed: 4 }
    const asked = askedIn(sent, "prompt")
    assert.deepEqual([asked.prompt, askedIn({ prompt: "Plain." }, "prompt").prompt, askedIn(undefined, "prompt")], ["A boat beside image 1.", "Plain.", { settings: {} }])
    assert.deepEqual(asked.settings, { duration_s: 8, aspect_ratio: "9:16", seed: 4 })
    assert.deepEqual(said({ aspect_ratio: "9:16" }, asked.settings).slice(0, 2).map((row) => row.slice(0, 3)), [["Length", "8 s", "expander"], ["Shape", "9:16", "person"]])
  })
  it("say what went out, where that isn't what somebody set", () => {
    const rows = rowsOf(fields, { duration_s: 40, aspect_ratio: "9:16", turbo: false }, { sent: { duration_s: 15, aspect_ratio: "9:16" } })
    assert.deepEqual(rows.map(({ label, shown, by }) => [label, shown, by]), [["Length", "15 s (set: 40 s)", "person"], ["Shape", "9:16", "person"], ["Turbo", "Off", "person"]])
  })
  it("say what isn't chosen yet, and nothing of what nobody sets", () => {
    assert.deepEqual(said({}, {}, true)[0], ["Length", "5 s", undefined, 5])
    assert.deepEqual(said({}, {}), [["Length", "5 s", undefined, 5], ["Turbo", "On", undefined, true]])
    assert.deepEqual(rowsOf([{ field: "megapixels", type: "number", label: "Megapixels", inferable: true }, { field: "keep_size", type: "toggle", label: "Keep the size", inferable: true }], {}, { chosen: { megapixels: 2, keep_size: true } }).map(({ shown }) => shown), ["As the original"])
    assert.deepEqual(said({}), [["Length", "From your words", undefined, undefined], ["Shape", "From your words", undefined, undefined], ["Turbo", "On", undefined, true]])
  })
  it("say nothing as settled while the model is still to be chosen", () => {
    assert.deepEqual(rowsOf(fields, { aspect_ratio: "1:1" }, { auto: true }).map(({ label, shown }) => [label, shown]), [["Length", "From your words"], ["Shape", "1:1"], ["Turbo", "From your words"]])
    assert.deepEqual(rowsOf(fields, { aspect_ratio: "1:1" }, { auto: true, asWritten: true }).map(({ label, shown }) => [label, shown]), [["Shape", "1:1"]])
  })
  it("leave out what has no effect in this call, unless somebody set it", () => {
    const h3 = [
      { field: "generate_audio", type: "toggle", label: "Generate audio", default: true, inferable: true, hidden: true },
      { field: "hear_source_audio", type: "toggle", label: "Hear source audio", default: false, inferable: true, hidden: true },
      { field: "carried_frames", type: "choice", label: "Carried frames", options: [22, 39], default: 22, inferable: true, hidden: true, when: { field: "pickup", for_rewriter: true } },
    ]
    const rows = (values, given) => rowsOf(h3, values, given).map(({ label, shown }) => `${label}: ${shown}`)
    assert.deepEqual(rows({}, { chosen: {}, hears: false }), ["Sound: Made with the picture"])
    assert.deepEqual(rows({ pickup: { take: "<shot.1>" } }, { chosen: { generate_audio: false } }), ["Sound: None", "Hear source audio: Off", "Carried frames: 22"])
    assert.deepEqual(rows({}, { chosen: { generate_audio: false, hear_source_audio: true } }), ["Sound: The source's", "Hear source audio: On"])
    assert.deepEqual(rows({ carried_frames: 39 }, { chosen: {}, hears: false }), ["Sound: Made with the picture", "Carried frames: 39"])
  })
})

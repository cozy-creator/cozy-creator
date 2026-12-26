import { spawn } from "node:child_process"
import { test } from "@playwright/test"
import { createScratchProject, runCozy } from "../harness"

// A sentence typed word by word right after the page's event stream broke off once. Notes every state of the field that is shorter than the
// one before: words already typed were gone for a moment. WRONG: the field or the project doesn't say what was typed.
const { RUNS = "16", FRAME_MS = "0", STREAM_MS = "0", AGENT = "" } = process.env
for (let run = 0; run < Number(RUNS); run++) test(`WORDS ${run}`, async ({ page }) => {
  test.setTimeout(90_000)
  const proj = createScratchProject("words")
  try {
    runCozy(["apply", "-f", "-"], proj.projectDir, 'hat:\n  kind: image\nshot:\n  kind: image\n  qwen-image-2/image:\n    prompt: "a red fox on a pier"\n')
    await page.addInitScript(({ frame, late }) => {
      const s = { down: false, cut: [] as Array<() => void> }, own = window.fetch
      Object.assign(window, { s })
      if (frame) { const own = window.requestAnimationFrame.bind(window); window.requestAnimationFrame = (then) => window.setTimeout(() => own(then), frame) }
      window.fetch = async (input, init) => {
        if (!String(input).endsWith("/v1/events")) return own(input, init)
        if (s.down) throw new TypeError("Failed to fetch")
        const cut = new AbortController()
        s.cut.push(() => cut.abort())
        const answer = await own(input, { ...init, signal: AbortSignal.any([cut.signal, ...(init?.signal ? [init.signal] : [])]) })
        if (!late) return answer
        // Each piece of the stream so much later, in its turn.
        let last = Promise.resolve()
        const wait = new TransformStream<Uint8Array, Uint8Array>({ transform(chunk, to) {
          const at = performance.now() + late
          last = last.then(() => new Promise<void>((go) => setTimeout(() => { try { to.enqueue(chunk) } catch { /* cut off */ } go() }, Math.max(0, at - performance.now()))))
        } })
        return new Response(answer.body!.pipeThrough(wait), { status: answer.status, headers: answer.headers })
      }
    }, { frame: Number(FRAME_MS), late: Number(STREAM_MS) })
    await page.goto(`${proj.url}/nodes/shot`)
    const field = page.locator('[data-focused-asset="shot"] .focus-body .mention-text').first()
    const toTheMiddle = async () => { await field.click({ timeout: 20_000 }); await page.keyboard.press("End"); for (const _ of " on a pier") await page.keyboard.press("ArrowLeft") }
    await toTheMiddle()
    await page.keyboard.type(", quick")
    await page.evaluate(() => { const { s } = window as unknown as { s: { down: boolean; cut: Array<() => void> } }; s.down = true; for (const cut of s.cut.splice(0)) cut() })
    await field.waitFor({ state: "hidden" })
    await page.evaluate(() => { (window as unknown as { s: { down: boolean } }).s.down = false })
    await field.waitFor({ timeout: 20_000 })
    await toTheMiddle()
    await field.evaluate((field) => {
      const at = [field.textContent!]
      Object.assign(window, { at })
      new MutationObserver(() => { if (at.at(-1) !== field.textContent) at.push(field.textContent!) }).observe(field, { subtree: true, childList: true, characterData: true })
    })
    // Another writer in another box all the while.
    const agent = AGENT ? spawn("bash", ["-c", `for n in $(seq 1 400); do rev=$(cozy get hat --json | grep -o '"rev": *"[^"]*"' | head -1 | sed 's/.*: *"//; s/"$//'); printf 'hat:\\n  kind: image\\n  rev: "%s"\\n  description: "hat %s"\\n' "$rev" "$n" | cozy apply -f - > /dev/null 2>&1; done`], { cwd: proj.projectDir, stdio: "ignore", detached: true }) : null
    const words = " and then it sits down and looks at the sea for a while until the rain comes in from the west"
    for (const word of words.match(/ \w+/g)!) { await page.keyboard.type(word, { delay: 5 }); await page.waitForTimeout(260) }
    await page.waitForTimeout(1500)
    if (agent?.pid) try { process.kill(-agent.pid) } catch { /* it ended */ }
    const all = await page.evaluate(() => (window as unknown as { at: string[] }).at)
    const back = all.flatMap((is, n) => (n && is.length < all[n - 1].length ? [`${all[n - 1].slice(-34)} -> ${is.slice(-34)}`] : []))
    const saved = JSON.parse(runCozy(["get", "shot", "--json"], proj.projectDir)).nodes.shot["qwen-image-2/image"].prompt
    const want = `a red fox, quick${words} on a pier`
    const good = saved === want && (await field.textContent()) === want
    console.log(`WORDS ${good ? "saved right" : "WRONG"}, ${back.length ? "FELL BACK" : "never fell back"}${good && !back.length ? "" : ` ${JSON.stringify({ back, saved })}`}`)
  } finally { proj.cleanup() }
})

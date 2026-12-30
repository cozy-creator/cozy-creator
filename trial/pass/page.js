// page.js <url> <folder> <seconds> <machine>: B4 in a real browser. Somebody asks the video box's chat for a loop over both shots, starts it, and while the first shot is being made types into another box, with a size and a shape in the words.
// Files in the folder say how far it is: `started` (the loop runs), `typed` (the other box has its words). It stays on that box until the folder has `enough`.
const { chromium } = require("/opt/room/pw/node_modules/playwright"), fs = require("fs")
const [url, out, most, machine] = [process.argv[2].replace(/\/$/, ""), process.argv[3], Number(process.argv[4]), process.argv[5]]
const began = Date.now(), left = () => most * 1000 - (Date.now() - began), say = (...a) => console.log(((Date.now() - began) / 1000).toFixed(1), "page", ...a), mark = (n) => fs.writeFileSync(`${out}/${n}`, "")
const TYPED = "A grey heron stands in tall reeds at first light, mist on the water. A portrait picture, twice as tall as it is wide, about 2 megapixels."
;(async () => {
  const browser = await chromium.launch(), page = await (await browser.newContext({ viewport: { width: 1440, height: 900 } })).newPage(), errors = []
  page.on("console", (m) => m.type() === "error" && errors.push(m.text().slice(0, 200))); page.on("pageerror", (e) => errors.push("page: " + String(e).slice(0, 200))); page.on("response", (r) => r.status() >= 500 && errors.push(`${r.status()} ${r.url().slice(-80)}`))
  let n = 0; const shot = (name) => page.screenshot({ path: `${out}/page-${++n}-${name}.png` }).catch(() => {})
  const until = async (what, look, s) => { const end = Date.now() + Math.min(s * 1000, left()); while (Date.now() < end) { const got = await look().catch(() => null); if (got) return got; await page.waitForTimeout(200) } say("never:", what); await shot("never"); return null }
  const open = async (box) => { await page.goto(`${url}/nodes/${box}`); await page.locator(`section.focus-viewport[data-focused-asset="${box}"]`).waitFor({ timeout: 40000 }) }
  const bar = page.locator("section.dl-bar"), status = async () => (await bar.count()) ? bar.first().getAttribute("data-director-loop-status") : null
  await open("Film"); await page.locator("#tab-chat").click(); const toggle = page.locator('[data-testid="director-loop-toggle"]')
  if (await until("the switch of the loop", () => toggle.count(), 15)) if (!/on/i.test(await toggle.first().innerText())) await toggle.first().click()
  await page.waitForTimeout(800); await page.locator(".director-composer [contenteditable]").first().click(); await page.keyboard.type(fs.readFileSync(`${out}/words.txt`, "utf8").trim(), { delay: 2 }); await page.locator("button.director-send").click(); say("asked")
  if (!(await until("a proposal", async () => (await status()) === "proposed", 240))) { say("WRONG no proposal"); process.exit(1) }
  await shot("proposed"); const cap = bar.locator("input.dl-cap-input"); if (await cap.count()) await cap.fill("2.50")
  if (/\$\s?\d/.test(await bar.innerText())) say("WRONG the loop names dollars")
  say("proposed:", (await bar.innerText()).replace(/\n+/g, " | ").slice(0, 400)); await bar.getByRole("button", { name: "Start loop" }).click()
  if (!(await until("the loop runs", async () => (await status()) === "running", 40))) { say("WRONG it doesn't start:", (await bar.innerText()).slice(0, 300)); process.exit(1) }
  mark("started"); await shot("running"); await until("the first shot is being made", async () => fs.existsSync(`${out}/making`), 180)
  await open("Poster"); const focus = page.locator('section.focus-viewport[data-focused-asset="Poster"]'), drawer = focus.locator("[data-enhanced-drawer]"), badge = drawer.locator(".enhanced-drawer-badge"); if (!(await drawer.locator(".enhanced-drawer-text").count())) await drawer.locator(".enhanced-drawer-toggle").click()
  await focus.locator('[contenteditable][data-field="prompt"]').click(); await page.keyboard.type(TYPED, { delay: 8 }); const typed = Date.now(); say("typed"); mark("typed")
  const seen = []; let shown = ""; const look = async () => { const b = (await badge.count()) ? (await badge.first().innerText()).trim() : "-"; if (b !== shown) { shown = b; seen.push(`${((Date.now() - typed) / 1000).toFixed(1)} s ${b}`) } return b }
  while (left() > 5000 && !fs.existsSync(`${out}/enough`)) { await look().catch(() => 0); if (seen.length === 2 && !fs.existsSync(`${out}/snapped`)) { mark("snapped"); await shot("queued") } await page.waitForTimeout(200) }
  say("SHOWN the badge of the box typed in:", seen.join(" | ")); await shot("poster"); await open("Film"); await page.locator("#tab-chat").click(); await page.waitForTimeout(1500); await shot("film")
  const real = errors.filter((e) => !/favicon/.test(e)); say(real.length ? "WRONG errors in the page: " + real.join(" | ").slice(0, 900) : "ok no error in the page's console"); say("PAGE DONE"); await browser.close()
})().catch((e) => { say("WRONG the page's script:", String(e.stack).slice(0, 500)); process.exit(1) })

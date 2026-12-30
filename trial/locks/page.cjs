// page.cjs <file with the address>: a page that stays open on the project while it's locked and unlocked; "off" in the file closes it, "end" ends it
const { chromium } = require("playwright-core"), fs = require("fs")
;(async () => { const b = await chromium.launch({ executablePath: "/usr/bin/google-chrome", args: ["--no-sandbox"] }); let p = null, at = "", n = 0
for (;;) { let url = ""; try { url = fs.readFileSync(process.argv[2], "utf8").trim() } catch {} if (url === "end") break
if (url && url !== at) { at = url; if (p) await p.close(); p = null; if (url !== "off") { p = await b.newPage({ viewport: { width: 1500, height: 950 } }); await p.goto(url).catch(() => {}) } }
if (p) await p.mouse.wheel(0, n++ % 2 ? 300 : -300).catch(() => {}); await new Promise((r) => setTimeout(r, 250)) } await b.close() })()

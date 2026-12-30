import { chromium } from "@playwright/test"
import { execFileSync } from "node:child_process"
import fs from "node:fs"
import path from "node:path"
export const OUT = process.env.OUT, HOME = process.env.HOME, COZY = process.env.COZY_BIN
fs.mkdirSync(OUT, { recursive: true })
export const cozy = (...a) => { try { return execFileSync(COZY, a, { encoding: "utf8", cwd: HOME, stdio: ["ignore", "pipe", "pipe"] }) } catch (e) { console.log("!! cozy", a.join(" "), String(e.stdout), String(e.stderr)); return "" } }
export async function start({ dev = false, as = null } = {}) {
  const conf = HOME + "/.cozy/config.toml", web = process.env.WEB
  if (web) fs.appendFileSync(conf, `${fs.existsSync(conf) && fs.readFileSync(conf, "utf8").includes("dev = true") ? "" : "dev = true\n"}[calcifer]\ndevelopment_web = "127.0.0.1:5173"\n`)
  const url = JSON.parse(cozy("open", "--port", process.env.PORT, "--json").trim().split("\n").pop()).url.replace(/\/+$/, "")
  const browser = await chromium.launch()
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, baseURL: url, permissions: ["clipboard-read", "clipboard-write"] })
  const page = await context.newPage()
  // Without a person's own Hub: `as` is who the page is told is signed in; and never the forms for developers, which this page's config opens.
  await page.addInitScript(({ dev, as }) => {
    const real = window.fetch.bind(window)
    window.fetch = async (input, init) => {
      const at = new URL(String(input?.url ?? input), location.origin).pathname, how = init?.method ?? "GET", answer = await real(input, init)
      const change = at === "/v1/settings" ? (j) => ({ ...j, dev }) : !as ? null : at === "/v1/status" ? (j) => ({ ...j, signed_in: true }) : at === "/v1/account" && how === "GET" ? () => as : null
      if (!change || !answer.ok) return answer
      return new Response(JSON.stringify(change(await answer.json())), { status: 200, headers: answer.headers })
    }
  }, { dev, as })
  page.on("console", (m) => m.type() === "error" && console.log("console:", m.text(), m.location().url))
  page.on("pageerror", (e) => console.log("PAGEERROR", String(e)))
  page.on("response", (r) => r.status() >= 400 && console.log("http", r.status(), r.request().method(), r.url().replace(url, "")))
  let n = 0
  const words = fs.createWriteStream(OUT + "/words.md")
  const kit = {
    page, url, browser, context,
    async snap(name, { of = "body", clip } = {}) {
      await page.waitForTimeout(450)
      const file = `${String(++n).padStart(2, "0")}-${name}.png`
      await page.screenshot({ path: path.join(OUT, file), clip })
      const text = await page.locator(of).first().innerText({ timeout: 2000 }).catch(() => "?")
      const over = await page.evaluate(() => [...document.querySelectorAll(".drawer *, .new-project *, .gate *, header.top *, .notes *, .gone-list *, [role=menu] *")].filter((e) => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0 && getComputedStyle(e).visibility !== "hidden" && !e.closest("[aria-hidden]") && (r.right > innerWidth + 1 || r.left < -1 || (e.scrollWidth > e.clientWidth + 2 && getComputedStyle(e).overflowX === "hidden")) }).slice(0, 8).map((e) => `${e.tagName}.${e.className} "${(e.textContent ?? "").slice(0, 40)}"`))
      words.write(`\n## ${file}\n${page.url().replace(url, "")}\n\n${text}\n${over.length ? `CUT: ${over.join(" | ")}\n` : ""}`)
      console.log("snap", file)
    },
    async step(name, fn) { try { await fn() } catch (e) { console.log("STEP", name, String(e).split("\n").slice(0, 6).join(" / ")); await page.screenshot({ path: path.join(OUT, `x-${name.replace(/\W+/g, "-")}.png`) }).catch(() => {}) } },
    async menu(entry) { await page.getByRole("button", { name: "Menu", exact: true }).click(); if (entry) await page.getByRole("menuitem", typeof entry === "string" ? { name: entry, exact: true } : { name: entry }).click() },
    async small() { await page.setViewportSize({ width: 1280, height: 720 }) },
    async large() { await page.setViewportSize({ width: 1440, height: 900 }) },
    say: (...a) => { console.log(...a); words.write(`\n> ${a.join(" ")}\n`) },
    async end() { words.end(); await browser.close(); try { const f = ["/run/cozy/calcifer.lock.holder", "/.cozy/run/calcifer.lock.holder"].map((x) => HOME + x).concat(execFileSync("find", [HOME, "-name", "calcifer.lock.holder"], { encoding: "utf8" }).trim().split("\n")).find((x) => x && fs.existsSync(x)); process.kill(JSON.parse(fs.readFileSync(f, "utf8")).pid, "SIGTERM") } catch (e) { console.log("end", String(e)) } },
  }
  return kit
}

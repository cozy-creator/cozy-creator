// fresh-page.mjs <url> <picture>: a project's page in a browser: its canvas draws, and nothing in it fails. Run in web/journeys, for its Playwright.
import { createRequire } from "node:module"
const { chromium } = createRequire(`${process.cwd()}/`)("@playwright/test")
const [url, picture] = process.argv.slice(2)
const browser = await chromium.launch({ args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"] })
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } }), wrong = []
page.on("console", (said) => said.type() === "error" && wrong.push(said.text()))
page.on("pageerror", (error) => wrong.push(String(error)))
page.on("response", (answer) => answer.status() >= 500 && wrong.push(`${answer.status()} ${answer.url()}`))
await page.goto(url, { timeout: 60000 })
await page.locator(".canvas-root").waitFor({ timeout: 60000 })
await page.waitForTimeout(3000)
await page.screenshot({ path: picture })
console.log(await page.title(), "|", (await page.locator("body").innerText()).replace(/\s+/g, " ").slice(0, 400))
await browser.close()
if (wrong.length) { console.error(wrong.join("\n")); process.exit(1) }

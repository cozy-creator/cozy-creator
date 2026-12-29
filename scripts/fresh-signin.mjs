// fresh-signin.mjs hub <port> | page <url> <picture>: signing in on Cozy's page, at a Hub that's only this file: it takes any email and
// the code 123456, checks no signature, and has no real account. Run in web/journeys, for its Playwright.
import { createServer } from "node:http"
import { createRequire } from "node:module"
const [what, where, picture] = process.argv.slice(2)
const CODE = "123456"
const CHALLENGE = Buffer.alloc(32, 7).toString("base64url")
const signedIn = { token_set: { access_token: "stand-in", token_type: "Bearer", expires_in: 3600 }, device_key: { id: "dk_0123456789abcdef" } }
const answers = {
  "POST /v1/auth/v1/device-keys/enroll/begin": () => [200, { enrollment_id: "enrollment", challenge: CHALLENGE }],
  "POST /v1/auth/v1/device-keys/enroll/finish": (asked) => (asked.code === CODE ? [200, signedIn] : [400, { error: { code: "invalid_code", message: "Wrong code" } }]),
  "POST /v1/auth/v1/device-keys/login/begin": () => [200, { challenge_id: "challenge", challenge: CHALLENGE }],
  "POST /v1/auth/v1/device-keys/login/finish": () => [200, signedIn],
  "GET /v1/accounts/current": () => [200, { name: "stranger", user_id: "u1", orgs: [], admin: false }],
  "GET /v1/credit": () => [200, { credit: { available_usd_micros: 0 } }],
}
if (what === "hub") {
  createServer((request, response) => {
    let body = ""
    request.on("data", (part) => (body += part))
    request.on("end", () => {
      const key = `${request.method} ${request.url.split("?")[0]}`
      const [status, said] = answers[key]?.(body ? JSON.parse(body) : {}) ?? [404, { error: { code: "not_found", message: "Not here" } }]
      console.log(status, key)
      response.writeHead(status, { "Content-Type": "application/json" }).end(JSON.stringify(said))
    })
  }).listen(Number(where), "127.0.0.1")
} else {
  const { chromium } = createRequire(`${process.cwd()}/`)("@playwright/test")
  const browser = await chromium.launch()
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
  const shot = (name) => page.screenshot({ path: picture.replace(".png", `-${name}.png`) })
  try {
    await page.goto(`${where.replace(/\/$/, "")}/account`, { timeout: 60000 })
    await page.getByText("Sign in or sign up").waitFor({ timeout: 30000 })
    await shot("1-out")
    await page.locator("input:visible").first().fill("stranger@example.com")
    await page.keyboard.press("Enter")
    await page.locator('input[autocomplete="one-time-code"]').first().waitFor({ timeout: 30000 })
    await shot("2-code")
    await page.locator('input[autocomplete="one-time-code"]').first().click()
    await page.keyboard.type(CODE)
    const credit = page.getByRole("link", { name: "Buy credit" })
    await credit.waitFor({ timeout: 5000 }).catch(() => page.keyboard.press("Enter"))
    await credit.waitFor({ timeout: 30000 })
    console.log("signed in; credit is bought at", await credit.getAttribute("href"))
    await shot("3-in")
  } catch (error) {
    await shot("failed")
    console.error(String(error), "\n", (await page.locator("body").innerText()).slice(0, 1500))
    process.exitCode = 1
  }
  await browser.close()
}

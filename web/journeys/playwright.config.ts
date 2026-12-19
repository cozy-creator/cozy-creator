import { defineConfig } from "@playwright/test"
import { execFileSync } from "node:child_process"
import path from "node:path"

function resolveUiUrl(): string {
  if (process.env.COZY_UI_URL) return process.env.COZY_UI_URL
  try {
    const env = { ...process.env }
    delete env.COZY_HOME
    const raw = execFileSync(process.env.COZY_BIN ?? "cozy", ["open", "--json"], {
      env,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "ignore"],
    })
    const parsed = JSON.parse(raw.trim().split("\n").pop() ?? "{}") as { url?: string }
    if (parsed.url) return parsed.url.replace(/\/+$/, "")
  } catch {
    // Fall back to default Calcifer port
  }
  return "http://127.0.0.1:8818"
}

const baseURL = resolveUiUrl()
const artifactsRoot = process.env.COZY_JOURNEY_ARTIFACTS ?? path.resolve("artifacts")

export default defineConfig({
  testDir: "./specs",
  fullyParallel: false,
  workers: 1,
  retries: 0,
  timeout: 180_000,
  expect: {
    timeout: 20_000,
  },
  outputDir: path.join(artifactsRoot, "playwright-results"),
  reporter: [
    ["list"],
    ["json", { outputFile: path.join(artifactsRoot, "playwright-report.json") }],
  ],
  use: {
    baseURL,
    viewport: { width: 1440, height: 900 },
    trace: "retain-on-failure",
    video: "retain-on-failure",
    screenshot: "only-on-failure",
    actionTimeout: 15_000,
  },
  projects: [
    {
      name: "chromium",
      use: { browserName: "chromium" },
    },
  ],
})

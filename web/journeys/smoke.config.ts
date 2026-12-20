import { defineConfig } from "@playwright/test"
import config from "./playwright.config"

// Keep an explicitly selected, paid smoke run separate from the CI spec matrix.
export default defineConfig(config, {
  testDir: ".",
  testMatch: "canvas-smoke.ts",
  timeout: 0,
})

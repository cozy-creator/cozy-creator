import { defineConfig } from "@playwright/test"
import config from "./playwright.config"

// This is a local diagnosis of fast keyboard input. It never selects the GPU smoke.
export default defineConfig(config, {
  testDir: ".",
  testMatch: "rapid-typing.ts",
})

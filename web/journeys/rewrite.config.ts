import { defineConfig } from "@playwright/test"
import config from "./playwright.config"

// The box's rewrite drawer, with the rewriter's answers stubbed. It never selects the GPU smoke.
export default defineConfig(config, {
  testDir: ".",
  testMatch: "rewrite-drawer.ts",
})

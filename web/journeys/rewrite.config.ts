import { defineConfig } from "@playwright/test"
import config from "./playwright.config"

// The box's rewrite drawer and a project's leftover files, with what a render would answer stubbed. It never selects the GPU smoke.
export default defineConfig(config, {
  testDir: ".",
  testMatch: ["rewrite-drawer.ts", "leftovers.ts"],
})

import { defineConfig } from "@playwright/test"
import config from "./playwright.config"

// The rewrite drawer, leftover files, and Undo, drafts and takes in Focus: nothing is rendered, and what a render would answer is stubbed. It never selects the GPU smoke.
export default defineConfig(config, {
  testDir: ".",
  testMatch: ["rewrite-drawer.ts", "leftovers.ts", "focus-canvas.ts"],
})

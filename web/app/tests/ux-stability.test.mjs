import assert from "node:assert/strict"
import { existsSync, readFileSync } from "node:fs"
import { registerHooks } from "node:module"
import { dirname, resolve } from "node:path"
import { describe, it } from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

import { QueryClient, QueryObserver } from "@tanstack/react-query"
import ts from "typescript"

if (typeof globalThis.document === "undefined") {
  globalThis.document = {
    visibilityState: "visible",
    addEventListener() {},
    removeEventListener() {},
  }
}
if (typeof globalThis.window === "undefined") {
  globalThis.window = {
    addEventListener() {},
    removeEventListener() {},
  }
}

registerHooks({
  resolve(specifier, context, nextResolve) {
    if ((specifier.startsWith("./") || specifier.startsWith("../")) && context.parentURL?.startsWith("file:")) {
      const baseDir = dirname(fileURLToPath(context.parentURL))
      for (const candidate of [
        resolve(baseDir, `${specifier}.ts`),
        resolve(baseDir, `${specifier}.tsx`),
        resolve(baseDir, specifier, "index.ts"),
      ]) {
        if (existsSync(candidate)) {
          return { url: pathToFileURL(candidate).href, shortCircuit: true }
        }
      }
    }
    return nextResolve(specifier, context)
  },
  load(url, context, nextLoad) {
    if (url.endsWith(".css")) {
      return { format: "module", source: "export default {};", shortCircuit: true }
    }
    if (url.endsWith(".json")) {
      const source = `export default ${readFileSync(fileURLToPath(url), "utf8")};`
      return { format: "module", source, shortCircuit: true }
    }
    if (url.endsWith(".tsx") || (url.endsWith(".ts") && !url.includes("/node_modules/"))) {
      const raw = readFileSync(fileURLToPath(url), "utf8")
      const { outputText } = ts.transpileModule(raw, {
        compilerOptions: {
          module: ts.ModuleKind.ESNext,
          target: ts.ScriptTarget.ES2022,
          jsx: ts.JsxEmit.ReactJSX,
        },
        fileName: fileURLToPath(url),
      })
      return { format: "module", source: outputText, shortCircuit: true }
    }
    return nextLoad(url, context)
  },
})

const { sameNodeTakePlaceholder } = await import("../src/canvas/takeDetailsData.ts")
const { latestSample, limitsOf, STALE_MS } = await import("../src/panels/machines/GpuGauges.tsx")

describe("cl-1429: GpuGauges stale retention (no collapse/unmount)", () => {
  const sampleAt = (heard, busy_percent, throttles = []) => ({
    at: heard,
    heard,
    gpus: [
      {
        index: 0,
        busy_percent,
        memory_used_bytes: 12 * 1024 ** 3,
        memory_total_bytes: 24 * 1024 ** 3,
        power_w: 350,
        power_limit_w: 400,
        temperature_c: 72,
        throttles,
      },
    ],
  })

  it("returns undefined only when no reading has ever arrived", () => {
    assert.equal(latestSample([], 10_000), undefined)
  })

  it("marks readings within STALE_MS as live (stale: false)", () => {
    const first = sampleAt(10_000, 88)
    const res = latestSample([first], 10_000 + STALE_MS - 1)
    assert.ok(res)
    assert.equal(res.stale, false)
    assert.equal(res.sample, first)
  })

  it("retains the last reading dimmed (stale: true) past STALE_MS instead of unmounting", () => {
    const last = sampleAt(10_000, 96, ["power_cap"])
    const paused5s = latestSample([last], 10_000 + STALE_MS)
    assert.ok(paused5s)
    assert.equal(paused5s.stale, true)
    assert.equal(paused5s.sample, last)

    const paused60s = latestSample([last], 10_000 + 60_000)
    assert.ok(paused60s)
    assert.equal(paused60s.stale, true)
    assert.equal(paused60s.sample.gpus[0].busy_percent, 96)
  })

  it("clears stale flag immediately when a fresh reading arrives", () => {
    const older = sampleAt(10_000, 96)
    const fresh = sampleAt(25_000, 42)
    const res = latestSample([older, fresh], 25_500)
    assert.ok(res)
    assert.equal(res.stale, false)
    assert.equal(res.sample, fresh)
  })

  it("extracts deduplicated inline throttle badges from readings", () => {
    const badges = limitsOf(sampleAt(10_000, 100, ["power_cap", "sw_thermal", "hw_thermal"]).gpus[0])
    assert.deepEqual(
      badges.map((b) => b.word),
      ["Power-limited", "Thermal"],
    )
  })
})

describe("cl-1429: TakeDetails same-node placeholder retention", () => {
  const takeV3 = {
    origin: "generated",
    tool: "cozy/flux-2",
    fields: { prompt: "edit <ref:hero> in moonlight" },
  }
  const takeV2 = {
    origin: "generated",
    tool: "cozy/flux-2",
    fields: { prompt: "edit <ref:hero> at dawn" },
  }

  it("retains previous take data when switching versions on the same node", () => {
    const kept = sameNodeTakePlaceholder("proj-1", "scene_a", takeV3, ["node-take-details", "proj-1", "scene_a", 3])
    assert.equal(kept, takeV3)
  })

  it("drops previous take data when switching to a different node", () => {
    const dropped = sameNodeTakePlaceholder("proj-1", "scene_b", takeV3, ["node-take-details", "proj-1", "scene_a", 3])
    assert.equal(dropped, undefined)
  })

  it("drops previous take data when switching to a different project", () => {
    const dropped = sameNodeTakePlaceholder("proj-2", "scene_a", takeV3, ["node-take-details", "proj-1", "scene_a", 3])
    assert.equal(dropped, undefined)
  })

  it("keeps Focus references populated across v3 -> v2 fetch on same node, and clears on Node A -> Node B", async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    let resolveV2
    let resolveNodeB
    const fetcher = (name, version) => {
      if (name === "scene_a" && version === 3) return Promise.resolve(takeV3)
      if (name === "scene_a" && version === 2) {
        return new Promise((resolve) => {
          resolveV2 = resolve
        })
      }
      return new Promise((resolve) => {
        resolveNodeB = resolve
      })
    }

    const opts = (projectId, servedName, versionNumber) => ({
      queryKey: ["node-take-details", projectId, servedName, versionNumber],
      queryFn: () => fetcher(servedName, versionNumber),
      staleTime: 60_000,
      placeholderData: (previousData, previousQuery) =>
        sameNodeTakePlaceholder(projectId, servedName, previousData, previousQuery?.queryKey),
    })

    const observer = new QueryObserver(client, opts("proj-1", "scene_a", 3))
    const unsub = observer.subscribe(() => {})

    // Wait for v3 to resolve
    await new Promise((r) => setTimeout(r, 10))
    assert.equal(observer.getCurrentResult().data, takeV3)
    assert.equal(observer.getCurrentResult().isPlaceholderData, false)

    // Switch take v3 -> v2 on SAME node: v3 stays as placeholder (no 220px column flash)
    observer.setOptions(opts("proj-1", "scene_a", 2))
    const midSwitch = observer.getCurrentResult()
    assert.equal(midSwitch.data, takeV3)
    assert.equal(midSwitch.isPlaceholderData, true)
    assert.equal(midSwitch.isLoading, false)

    // Resolve v2: transitions smoothly to v2
    resolveV2(takeV2)
    await new Promise((r) => setTimeout(r, 10))
    const afterV2 = observer.getCurrentResult()
    assert.equal(afterV2.data, takeV2)
    assert.equal(afterV2.isPlaceholderData, false)

    // Switch to DIFFERENT node (scene_b): must NOT retain scene_a's refs!
    observer.setOptions(opts("proj-1", "scene_b", 1))
    const switchedNode = observer.getCurrentResult()
    assert.equal(switchedNode.data, undefined)
    assert.equal(switchedNode.isPlaceholderData, false)
    assert.equal(switchedNode.isLoading, true)

    resolveNodeB?.({ origin: "generated", tool: "cozy/flux-2", fields: { prompt: "other" } })
    unsub()
    client.clear()
  })
})

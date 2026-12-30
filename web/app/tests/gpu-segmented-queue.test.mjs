import assert from "node:assert/strict"
import { existsSync, readFileSync } from "node:fs"
import { registerHooks } from "node:module"
import { dirname, resolve } from "node:path"
import { describe, it } from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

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
    if (url.endsWith(".ts") || url.endsWith(".tsx")) {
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

const { doingGpus, doingOf, gpuLabel, onlyBrings, operationCancelTargets, operationName, operationWords, resolvedRunGpus, segmentByGpu } = await import(
  "../src/panels/machines/activity.ts"
)

const { brokenWords, cameBackNew, stateWords, waitsForNew } = await import("../src/panels/machines/words.ts")

function makeGpu(index, overrides = {}) {
  return {
    index,
    name: "NVIDIA H100 80GB HBM3",
    memory_bytes: 80 * 1024 ** 3,
    driver: "570.124",
    memory_limit_bytes: 0,
    ...overrides,
  }
}

function makeMachine(gpuCount, overrides = {}) {
  const { status: statusOverrides, ...machineOverrides } = overrides
  return {
    name: gpuCount > 1 ? "banshou" : "gremmy",
    kind: "rental",
    state: "ready",
    running: 0,
    queued: 0,
    ...machineOverrides,
    status: {
      worker_id: "w-1",
      version: "0.30.0-rc.1",
      commit: "abcdef0",
      dev: false,
      capabilities: [],
      platform: "linux/x86_64",
      os_release: "Ubuntu 24.04",
      memory_bytes: 256 * 1024 ** 3,
      models_bytes: 0,
      started_at_ms: 1000,
      ssh_sessions: 0,
      phase: "ready",
      mode: "dedicated",
      gpus: Array.from({ length: gpuCount }, (_, i) => makeGpu(i)),
      disk_total_bytes: 500 * 1024 ** 3,
      disk_free_bytes: 300 * 1024 ** 3,
      disk_models_bytes: 0,
      disk_environments_bytes: 0,
      disk_runtime_bytes: 0,
      disk_runs_bytes: 0,
      disk_room_bytes: 300 * 1024 ** 3,
      disk_needs_bytes: 0,
      runs: [],
      models: [],
      environments: [],
      warm: [],
      activity: [],
      ahead: [],
      others: [],
      ...statusOverrides,
    },
  }
}

function makeRun(number, overrides = {}) {
  return {
    id: `run-${number}`,
    number,
    kind: "call",
    target: "cozy/flux-3-klein/generate",
    status: "in_progress",
    machine: "banshou",
    machine_state: "running",
    project_id: "proj-1",
    created_at_ms: 1000,
    started_at_ms: 2000,
    ...overrides,
  }
}

function makeDownload(id, subject = "cozy/qwen-image-2.1") {
  return {
    id,
    kind: "download",
    subject,
    runs: [3],
    names: ["PR-3"],
    unnamed: 0,
    bytes_done: 1024 ** 3,
    bytes_total: 4 * 1024 ** 3,
    stage: "downloading",
  }
}

describe("gpuLabel", () => {
  it("formats single, contiguous range, and disjoint GPU indices on any machine", () => {
    assert.equal(gpuLabel([0]), "GPU 0")
    assert.equal(gpuLabel([1]), "GPU 1")
    assert.equal(gpuLabel([0, 1]), "GPU 0\u20131")
    assert.equal(gpuLabel([0, 1, 2, 3]), "GPU 0\u20133")
    assert.equal(gpuLabel([0, 2]), "GPU 0, 2")
    assert.equal(gpuLabel([3, 1, 2, 1]), "GPU 1\u20133")
    assert.equal(gpuLabel([]), undefined)
    assert.equal(gpuLabel(undefined), undefined)
    assert.equal(gpuLabel([0], false), undefined)
  })
})

describe("segmentByGpu", () => {
  it("segments a 2-GPU machine with GPU 0 + GPU 1 + unassigned queued + download into 3 groups (GPU 0, GPU 1, Queue)", () => {
    const machine = makeMachine(2, {
      status: {
        activity: [makeDownload("dl-1", "cozy/wan-2.2")],
        runs: [
          { id: "run-1", state: "running", run: makeRun(1), gpus: [0] },
          { id: "run-2", state: "running", run: makeRun(2), gpus: [1] },
          {
            id: "run-3",
            state: "queued",
            run: makeRun(3, { status: "queued", machine_state: "queued", started_at_ms: null }),
            gpus: [],
          },
        ],
      },
    })
    const doing = doingOf(machine, "proj-1")
    const segments = segmentByGpu(machine, doing, (item) => doingGpus(item, machine))

    assert.deepEqual(
      segments.map((s) => ({
        key: s.key,
        kind: s.kind,
        label: s.label,
        idle: s.idle,
        items: s.items.map((item) => item.key),
      })),
      [
        { key: "gpu:0", kind: "gpu", label: "GPU 0", idle: false, items: ["run proj-1 1"] },
        { key: "gpu:1", kind: "gpu", label: "GPU 1", idle: false, items: ["run proj-1 2"] },
        {
          key: "general",
          kind: "general",
          label: "Queue",
          idle: false,
          items: ["dl-1", "run proj-1 3"],
        },
      ],
    )
  })

  it("segments a 2-GPU machine with a combined 2-GPU Ulysses job on [0, 1] + unassigned queued job into 2 groups (GPU 0–1, Queue)", () => {
    const machine = makeMachine(2, {
      status: {
        runs: [
          { id: "run-10", state: "running", run: makeRun(10, { target: "cozy/ltx-2.5/generate", gpu_width: 2 }), gpus: [0, 1] },
          {
            id: "run-11",
            state: "queued",
            run: makeRun(11, { status: "queued", machine_state: "queued", started_at_ms: null }),
            gpus: [],
          },
        ],
      },
    })
    const doing = doingOf(machine, "proj-1")
    const segments = segmentByGpu(machine, doing, (item) => doingGpus(item, machine))

    assert.deepEqual(
      segments.map((s) => ({
        key: s.key,
        label: s.label,
        detail: s.detail,
        idle: s.idle,
        items: s.items.map((item) => item.key),
      })),
      [
        {
          key: "gpu:0,1",
          label: "GPU 0\u20131",
          detail: "2 GPUs",
          idle: false,
          items: ["run proj-1 10"],
        },
        {
          key: "general",
          label: "Queue",
          detail: undefined,
          idle: false,
          items: ["run proj-1 11"],
        },
      ],
    )
  })

  it("shows GPU 1 as Idle when GPU 0 is busy on a 2-GPU machine (and preserves physical order when GPU 1 is busy)", () => {
    const gpu0Busy = makeMachine(2, {
      status: {
        runs: [{ id: "run-1", state: "running", run: makeRun(1), gpus: [0] }],
      },
    })
    const s0 = segmentByGpu(gpu0Busy, doingOf(gpu0Busy, "proj-1"), (item) => doingGpus(item, gpu0Busy))
    assert.deepEqual(
      s0.map((s) => ({ label: s.label, idle: s.idle, count: s.items.length })),
      [
        { label: "GPU 0", idle: false, count: 1 },
        { label: "GPU 1", idle: true, count: 0 },
      ],
    )

    const gpu1Busy = makeMachine(2, {
      status: {
        runs: [{ id: "run-2", state: "running", run: makeRun(2), gpus: [1] }],
      },
    })
    const s1 = segmentByGpu(gpu1Busy, doingOf(gpu1Busy, "proj-1"), (item) => doingGpus(item, gpu1Busy))
    assert.deepEqual(
      s1.map((s) => ({ label: s.label, idle: s.idle, count: s.items.length })),
      [
        { label: "GPU 0", idle: true, count: 0 },
        { label: "GPU 1", idle: false, count: 1 },
      ],
    )
  })

  it("segments a 4-GPU machine with [0, 1] combined + [2] single + [3] idle", () => {
    const machine = makeMachine(4, {
      status: {
        runs: [
          { id: "run-1", state: "running", run: makeRun(1, { gpu_width: 2 }), gpus: [0, 1] },
          { id: "run-2", state: "running", run: makeRun(2, { gpu_width: 1 }), gpus: [2] },
        ],
      },
    })
    const doing = doingOf(machine, "proj-1")
    const segments = segmentByGpu(machine, doing, (item) => doingGpus(item, machine))

    assert.deepEqual(
      segments.map((s) => ({
        key: s.key,
        label: s.label,
        detail: s.detail,
        idle: s.idle,
        items: s.items.map((item) => item.key),
      })),
      [
        { key: "gpu:0,1", label: "GPU 0\u20131", detail: "2 GPUs", idle: false, items: ["run proj-1 1"] },
        { key: "gpu:2", label: "GPU 2", detail: undefined, idle: false, items: ["run proj-1 2"] },
        { key: "gpu:3", label: "GPU 3", detail: undefined, idle: true, items: [] },
      ],
    )
  })

  it("returns an empty list for an all-idle machine so the clean empty state stays untouched", () => {
    const machine = makeMachine(2)
    assert.deepEqual(segmentByGpu(machine, doingOf(machine, "proj-1"), (item) => doingGpus(item, machine)), [])
  })

  it("places GPU-pinned queued jobs in their assigned GPU lane and unassigned queued jobs in Queue", () => {
    const machine = makeMachine(2, {
      status: {
        runs: [
          { id: "run-1", state: "running", run: makeRun(1), gpus: [0] },
          {
            id: "run-2",
            state: "queued",
            run: makeRun(2, { status: "queued", machine_state: "queued", started_at_ms: null }),
            gpus: [0],
          },
          {
            id: "run-3",
            state: "queued",
            run: makeRun(3, { status: "queued", machine_state: "queued", started_at_ms: null }),
            gpus: [],
          },
        ],
      },
    })
    const doing = doingOf(machine, "proj-1")
    const segments = segmentByGpu(machine, doing, (item) => doingGpus(item, machine))

    assert.deepEqual(
      segments.map((s) => ({ label: s.label, idle: s.idle, items: s.items.map((item) => item.key) })),
      [
        { label: "GPU 0", idle: false, items: ["run proj-1 1", "run proj-1 2"] },
        { label: "GPU 1", idle: true, items: [] },
        { label: "Queue", idle: false, items: ["run proj-1 3"] },
      ],
    )
  })

  it("keeps single-GPU machines compact with GPU 0 + Queue and never emits empty Idle GPU lanes", () => {
    const solo = makeMachine(1, {
      status: {
        runs: [
          { id: "run-1", state: "running", run: makeRun(1, { machine: "gremmy" }), gpus: [0] },
          {
            id: "run-2",
            state: "queued",
            run: makeRun(2, { machine: "gremmy", status: "queued", machine_state: "queued", started_at_ms: null }),
            gpus: [],
          },
        ],
      },
    })
    const sActive = segmentByGpu(solo, doingOf(solo, "proj-1"), (item) => doingGpus(item, solo))
    assert.deepEqual(
      sActive.map((s) => ({ label: s.label, idle: s.idle, count: s.items.length })),
      [
        { label: "GPU 0", idle: false, count: 1 },
        { label: "Queue", idle: false, count: 1 },
      ],
    )

    const soloDownloading = makeMachine(1, {
      status: {
        activity: [makeDownload("dl-1")],
      },
    })
    const sDl = segmentByGpu(
      soloDownloading,
      doingOf(soloDownloading, "proj-1"),
      (item) => doingGpus(item, soloDownloading),
    )
    assert.deepEqual(
      sDl.map((s) => ({ label: s.label, idle: s.idle, count: s.items.length })),
      [{ label: "Queue", idle: false, count: 1 }],
    )
  })

  it("does not clutter a multi-GPU machine with empty Idle GPU rows when only downloads/queued work exist", () => {
    const machine = makeMachine(2, {
      status: {
        activity: [makeDownload("dl-1")],
        runs: [
          {
            id: "run-3",
            state: "queued",
            run: makeRun(3, { status: "queued", machine_state: "queued", started_at_ms: null }),
            gpus: [],
          },
        ],
      },
    })
    const segments = segmentByGpu(machine, doingOf(machine, "proj-1"), (item) => doingGpus(item, machine))
    assert.deepEqual(
      segments.map((s) => ({ key: s.key, label: s.label, count: s.items.length })),
      [{ key: "general", label: "Queue", count: 2 }],
    )
  })

  it("does not emit an Idle lane for an out_of_service GPU and shows model names on heterogeneous GPUs", () => {
    const degraded = makeMachine(2, {
      status: {
        gpus: [makeGpu(0), makeGpu(1, { out_of_service: "Xid 79" })],
        runs: [{ id: "run-1", state: "running", run: makeRun(1), gpus: [0] }],
      },
    })
    const sDeg = segmentByGpu(degraded, doingOf(degraded, "proj-1"), (item) => doingGpus(item, degraded))
    assert.deepEqual(
      sDeg.map((s) => ({ label: s.label, idle: s.idle })),
      [{ label: "GPU 0", idle: false }],
    )

    const mixed = makeMachine(2, {
      status: {
        gpus: [makeGpu(0, { name: "RTX 4090" }), makeGpu(1, { name: "RTX 3090" })],
        runs: [{ id: "run-1", state: "running", run: makeRun(1), gpus: [0] }],
      },
    })
    const sMix = segmentByGpu(mixed, doingOf(mixed, "proj-1"), (item) => doingGpus(item, mixed))
    assert.deepEqual(
      sMix.map((s) => ({ label: s.label, detail: s.detail, idle: s.idle })),
      [
        { label: "GPU 0", detail: "RTX 4090", idle: false },
        { label: "GPU 1", detail: "RTX 3090", idle: true },
      ],
    )
  })
})

describe("what Calcifer does itself (cl-1761)", () => {
  const does = (kind, more = {}) => ({ id: kind, kind, subject: "", display_label: "", bytes_done: 0, bytes_total: 0, bytes_here: 0, started_at_ms: 1, runs: [], names: [], ...more })
  const result = does("result", { project: "alpha", runs: [11], names: ["ALPHA-11"], bytes_done: 12e6, bytes_total: 40e6 })

  it("is among what a machine does, before the machine says anything", () => {
    const machine = { name: "local", kind: "local", state: "stopped", running: 0, queued: 0, unverified: false, operations: [does("encrypt"), result] }
    const seen = (project) => doingOf(machine, project).map((one) => one.operation.kind)
    assert.deepEqual([seen("alpha"), seen("beta")], [["encrypt", "result"], ["encrypt"]])
  })

  it("is named as its view may know it", () => {
    assert.deepEqual([operationName(result, new Map([[11, "fox"]])), operationName(result), operationName(does("result", { unnamed: 1 }))], ["fox", "ALPHA-11", "Another project's result"])
    assert.deepEqual([operationWords(result), operationWords(does("result", { unnamed: 1 })), operationWords(does("encrypt"))], ["12MB of 40MB", "", ""])
    assert.equal(operationWords(does("send", { subject: "Files for fox", bytes_done: 1e6, bytes_total: 2e6 })), "1.0MB of 2.0MB · ahead of your render")
  })

  it("has one row for a model that's fetched by itself, and names no run in it (cl-1762)", () => {
    const fetched = (more) => does("download", { bytes_done: 1e9, bytes_total: 8e9, runs: [4], ...more })
    const words = (more) => operationWords(fetched(more)).split(" · ").slice(1)
    assert.deepEqual([words({ names: ["org/model@1"] }), words({ names: ["ALPHA-4"], project: "alpha" }), words({ runs: [], unnamed: 1 })], [[], ["for run ALPHA-4"], ["for 1 job"]])
    const job = { kind: "warm", number: 4 }
    assert.deepEqual([onlyBrings(job, fetched()), onlyBrings(job, undefined), onlyBrings({ ...job, kind: "call", project_id: "alpha" }, fetched())], [true, false, false])
  })

  it("offers no cancel for a result, whose run has ended", () => {
    assert.deepEqual(operationCancelTargets(result, []), [])
    assert.equal(operationCancelTargets({ ...result, kind: "download" }, []).length, 1)
  })
})

describe("resolvedRunGpus", () => {
  it("infers full machine GPU set only when active width equals all healthy GPUs and never guesses single GPU on multi-GPU", () => {
    const duo = makeMachine(2)
    const solo = makeMachine(1)

    assert.deepEqual(resolvedRunGpus([1], 1, true, duo), [1])
    assert.deepEqual(resolvedRunGpus([], 2, true, duo), [0, 1])
    assert.deepEqual(resolvedRunGpus([], 1, true, duo), [])
    assert.deepEqual(resolvedRunGpus([], 1, true, solo), [0])
    assert.deepEqual(resolvedRunGpus([], 2, false, duo), [])
  })

  it("handles other-project runs, other-client runs, and excludes canceled runs from GPU lanes", () => {
    const duo = makeMachine(2, {
      status: {
        runs: [
          { id: "run-locked", state: "running", locked: true, gpus: [0] },
          {
            id: "run-canceled",
            state: "running",
            run: makeRun(9, { status: "canceled" }),
            gpus: [1],
          },
        ],
        others: [
          {
            function: "cozy/wan-2.2/generate",
            client: "studio",
            running: true,
            width: 1,
            step: 5,
            steps: 20,
            bytes_left: 0,
            gpus: [1],
          },
          {
            function: "cozy/flux/generate",
            client: "laptop",
            running: false,
            width: 0,
            step: 0,
            steps: 0,
            bytes_left: 0,
            gpus: [],
          },
        ],
      },
    })
    const doing = doingOf(duo, "proj-1")
    const segments = segmentByGpu(duo, doing, (item) => doingGpus(item, duo))
    assert.deepEqual(
      segments.map((s) => ({
        key: s.key,
        label: s.label,
        idle: s.idle,
        kinds: s.items.map((item) => item.kind),
      })),
      [
        { key: "gpu:0", label: "GPU 0", idle: false, kinds: ["other"] },
        { key: "gpu:1", label: "GPU 1", idle: false, kinds: ["client"] },
        { key: "general", label: "Queue", idle: false, kinds: ["run", "client"] },
      ],
    )
  })
})

describe("this computer's own operations (cl-1761)", () => {
  const own = (operation) => ({ bytes_done: 0, bytes_total: 0, bytes_here: 0, started_at_ms: 0, runs: [], names: [], subject: "", ...operation })

  it("says what a download that no run waits for is for, once", () => {
    const libraries = own({ id: "download 1", kind: "download", display_label: "NVIDIA's libraries", stage: "needed once so that this computer's graphics card can be used", bytes_done: 312e6, bytes_total: 858e6 })
    assert.match(operationWords(libraries), /312.*858.*Needed once so that this computer's graphics card can be used$/)
    const starting = makeMachine(0, { kind: "local", state: "booting", boot: "downloading NVIDIA's libraries, 312 of 858 MB, because they aren't here yet", operations: [libraries] })
    assert.deepEqual(doingOf(starting, null).map((one) => [one.kind, one.words]), [["boot", ""], ["operation", undefined]])
    assert.equal(stateWords(starting, 0), "Starting up")
    assert.match(stateWords({ ...starting, operations: [] }, 0), /NVIDIA/)
    assert.match(operationWords(own({ id: "d", kind: "download", project: "harbour", runs: [3], names: ["KEY-3"] })), /for run KEY-3$/)
  })

  it("finds the work that waits for a rental that came back as a new machine", () => {
    const message = "ryuk came back as a new machine, probably after a restart. Nothing has been sent to it yet."
    const back = makeMachine(0, { name: "ryuk", kind: "rental", state: "ready", broken: { code: "machine_changed", message } })
    assert.deepEqual([stateWords(back, 0), brokenWords(back)], ["Came back as a new machine", ""])
    const waits = (run) => waitsForNew(run, [makeMachine(0, { name: "keena" }), back])?.name
    assert.equal(waits({ machine: "ryuk", waiting: message }), "ryuk")
    // In Cozy's queue it has no machine: its reason says which.
    assert.equal(waits({ waiting: message }), "ryuk")
    assert.equal(waits({ machine: "keena", waiting: "waiting for 2 GPUs" }), undefined)
    assert.equal(waits({ machine: "ryuk", settled_at_ms: 1 }), undefined)
    // Once it's ending there is nothing left to choose.
    assert.equal(cameBackNew({ ...back, state: "ending" }), false)
    assert.equal(cameBackNew({ ...back, broken: { code: "key_lost", message: "" } }), false)
  })

  it("says that a rental is ending, and what it waits for", () => {
    const ending = (more) => doingOf(makeMachine(0, { kind: "rental", state: "ending", ...more }), null).map((one) => [one.kind, one.name, one.words])
    assert.deepEqual(ending({}), [["boot", "Ending", "Costs money until the Hub confirms it has ended"]])
    assert.deepEqual(ending({ ending: "run KEY-3" }), [["boot", "Ending", "Ending once this finishes: run KEY-3"]])
  })

  it("says how much of an Edit's film is done, where no bytes move", () => {
    const film = own({ id: "edit 1", kind: "edit", display_label: "harbour", project: "harbour", share: 0.4, eta_s: 12 })
    assert.equal(operationWords(film), "40% · 12s left")
    assert.equal(operationWords({ ...film, share: 0.999, eta_s: undefined }), "99%")
    assert.equal(operationWords(own({ id: "edit of another 0", kind: "edit", unnamed: 1 })), "")
  })

  it("lists a file this page sends while it's sent, and stops it", async () => {
    const { listed, moving, stopMoving } = await import("../src/api/moving.ts")
    const { withFiles } = await import("../src/panels/machines/activity.ts")
    const file = { name: "lantern.mp4", size: 1000 }
    const rows = (kind, project) => doingOf(withFiles(makeMachine(0, { kind }), moving.get()), project).filter((one) => one.kind === "operation").map((one) => one.operation)
    let told
    const sending = listed(file, "harbour", new AbortController().signal, (signal, say) => {
      told = say
      return new Promise((_, reject) => signal.addEventListener("abort", () => reject(signal.reason)))
    })
    told("sending", 0.4)
    const [row] = rows("local", "harbour")
    assert.deepEqual([row.display_label, row.bytes_done, row.bytes_total, row.stops], ["lantern.mp4", 400, 1000, true])
    assert.equal(rows("rental", "harbour").length, 0)
    assert.equal(rows("local", "another").length, 0)
    assert.equal(stopMoving(row.id), true)
    await assert.rejects(sending, { name: "AbortError" })
    assert.deepEqual([moving.get().length, stopMoving(row.id)], [0, false])
  })

  it("shows a queued speculative prompt enhancement in Queue with box name, waiting state, and cancel target (cl-1855)", async () => {
    const { runCancelTarget, runName, waits, working } = await import("../src/panels/machines/activity.ts")
    const enhanceRun = makeRun(2, {
      id: "run-enhance-2",
      target: "_/prompt-enhancer/enhance",
      display_label: "Shot \u00b7 Prompt enhancement (Qwen-4)",
      status: "in_progress",
      machine_state: "queued",
      waiting: "waiting for a GPU",
      started_at_ms: 2000,
    })
    const machine = makeMachine(1, {
      status: {
        runs: [
          { id: "run-1", state: "running", run: makeRun(1), gpus: [0] },
          { id: "run-enhance-2", state: "queued", waiting: "waiting for a GPU", run: enhanceRun, gpus: [] },
        ],
      },
    })
    const doing = doingOf(machine, "proj-1")
    const segments = segmentByGpu(machine, doing, (item) => doingGpus(item, machine))
    assert.deepEqual(
      segments.map((s) => ({ key: s.key, label: s.label, items: s.items.map((item) => item.key) })),
      [
        { key: "gpu:0", label: "GPU 0", items: ["run proj-1 1"] },
        { key: "general", label: "Queue", items: ["run proj-1 2"] },
      ],
    )
    assert.equal(runName(enhanceRun, new Map()), "Shot \u00b7 Prompt enhancement (Qwen-4)")
    assert.equal(waits(enhanceRun), true)
    assert.equal(working(enhanceRun), false)
    assert.deepEqual(runCancelTarget(enhanceRun), {
      key: "run-enhance-2",
      project: "proj-1",
      run: "run-enhance-2",
      label: "run 2",
    })
  })
})

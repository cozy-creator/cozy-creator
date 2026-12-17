import assert from "node:assert/strict"
import test from "node:test"
import { loadTs } from "./_ts_loader.mjs"

const BYTES_DONE = 6_514_343_936
const BYTES_TOTAL = 6_515_326_976 // 983,040 bytes (983KB decimal / 960KiB binary) remaining

test("percentOf and incompleteFraction cap incomplete progress at 99% and reach 100% only when complete", async () => {
  const { incompleteFraction, percentOf } = await loadTs("panels/format.ts")

  const rawRatio = BYTES_DONE / BYTES_TOTAL
  assert.ok(rawRatio > 0.9998 && rawRatio < 1)
  assert.equal(percentOf(rawRatio), 99)
  assert.equal(percentOf(0.99985), 99)
  assert.equal(percentOf(0.995), 99)
  assert.equal(percentOf(0.99), 99)
  assert.equal(percentOf(0.5), 50)
  assert.equal(percentOf(0), 0)
  assert.equal(percentOf(-0.2), 0)
  assert.equal(percentOf(Number.NaN), 0)
  assert.equal(percentOf(1.0), 100)
  assert.equal(percentOf(1.25), 100)

  assert.equal(incompleteFraction(BYTES_DONE, BYTES_TOTAL), 0.99)
  assert.equal(percentOf(incompleteFraction(BYTES_DONE, BYTES_TOTAL)), 99)
  assert.equal(incompleteFraction(BYTES_TOTAL, BYTES_TOTAL), 1)
  assert.equal(percentOf(incompleteFraction(BYTES_TOTAL, BYTES_TOTAL)), 100)
  assert.equal(incompleteFraction(0, BYTES_TOTAL), 0)
  assert.equal(incompleteFraction(10, 0), undefined)
})

test("byteProgress, fetchedWords, fractionOf, and countWords show remaining bytes instead of bare 6.5GB of 6.5GB", async () => {
  const { percentOf } = await loadTs("panels/format.ts")
  const { byteProgress, countWords } = await loadTs("panels/runs/words.ts")
  const { clientFraction, fetchedWords, fractionOf } = await loadTs("panels/machines/activity.ts")

  assert.equal(byteProgress(BYTES_DONE, BYTES_TOTAL), "6.5GB of 6.5GB (983KB left)")
  assert.equal(byteProgress(BYTES_TOTAL, BYTES_TOTAL), "6.5GB of 6.5GB")
  assert.equal(byteProgress(2_100_000_000, 7_000_000_000), "2.1GB of 7.0GB")

  const op = {
    id: "dl-1",
    kind: "download",
    subject: "qwen/qwen-image",
    bytes_done: BYTES_DONE,
    bytes_total: BYTES_TOTAL,
    bytes_here: 0,
    started_at_ms: 1000,
    runs: [1],
    names: ["FIR-1"],
  }
  assert.equal(fractionOf(op), 0.99)
  assert.equal(percentOf(fractionOf(op)), 99)
  assert.equal(fetchedWords(op), "6.5GB of 6.5GB (983KB left)")

  const doneOp = { ...op, bytes_done: BYTES_TOTAL }
  assert.equal(fractionOf(doneOp), 1)
  assert.equal(percentOf(fractionOf(doneOp)), 100)
  assert.equal(fetchedWords(doneOp), "6.5GB of 6.5GB")

  assert.equal(
    countWords({
      stage: "downloading",
      completed: 0,
      total: 0,
      bytes_done: BYTES_DONE,
      bytes_total: BYTES_TOTAL,
      step_ms: 0,
      step_steady_ms: 0,
      at_ms: 1000,
    }),
    "6.5GB of 6.5GB (983KB left)"
  )
  assert.equal(
    countWords({
      stage: "compiling",
      completed: 0,
      total: 0,
      bytes_done: 0,
      bytes_total: 0,
      stage_fraction: 0.99985,
      step_ms: 0,
      step_steady_ms: 0,
      at_ms: 1000,
    }),
    "99%"
  )
  assert.equal(
    countWords({
      stage: "compiling",
      completed: 0,
      total: 0,
      bytes_done: 0,
      bytes_total: 0,
      stage_fraction: 1.0,
      step_ms: 0,
      step_steady_ms: 0,
      at_ms: 1000,
    }),
    "100%"
  )

  assert.equal(clientFraction({ running: true, step: 999, steps: 1000, function: "f", client: "c", bytes_left: 0 }), 0.99)
  assert.equal(clientFraction({ running: true, step: 1000, steps: 1000, function: "f", client: "c", bytes_left: 0 }), 1)
})

test("runCancelTarget, operationCancelTargets, and isTargetCanceling resolve cancellable runs and operations", async () => {
  const { isTargetCanceling, operationCancelTargets, runCancelTarget } = await loadTs("panels/machines/activity.ts")

  const projectRun = {
    id: "run-42",
    project_id: "proj-1",
    number: 42,
    name: "FIR-42",
    kind: "call",
    status: "in_progress",
    cancel_requested: false,
    target: "flux/generate",
    created_at_ms: 1000,
    output: [],
  }
  const maintJob = {
    id: "job-7",
    project_id: null,
    number: 7,
    name: "",
    kind: "install",
    status: "queued",
    cancel_requested: false,
    target: "cozy/install",
    created_at_ms: 1000,
    output: [],
  }
  const settledRun = { ...projectRun, id: "run-43", number: 43, status: "completed" }

  assert.deepEqual(runCancelTarget(projectRun), {
    key: "run-42",
    project: "proj-1",
    run: "run-42",
    label: "run FIR-42",
  })
  assert.deepEqual(runCancelTarget(maintJob), {
    key: "job-7",
    project: null,
    run: "job-7",
    label: "cozy/install",
  })
  assert.equal(runCancelTarget(settledRun), null)

  const doing = [
    { kind: "run", key: "run proj-1 42", run: projectRun },
    { kind: "run", key: "run  7", run: maintJob },
    { kind: "run", key: "run proj-1 43", run: settledRun },
  ]

  const ownDownload = {
    id: "dl-own",
    kind: "download",
    subject: "qwen/qwen-image",
    bytes_done: BYTES_DONE,
    bytes_total: BYTES_TOTAL,
    bytes_here: 0,
    started_at_ms: 1000,
    runs: [42, 43],
    names: ["FIR-42", "FIR-43"],
    project: "proj-1",
  }
  assert.deepEqual(operationCancelTargets(ownDownload, doing), [
    { key: "run-42", project: "proj-1", run: "run-42", label: "run FIR-42" },
  ])

  const otherProjectDownload = {
    ...ownDownload,
    id: "dl-other",
    runs: [],
    names: [],
    unnamed: 2,
    project: null,
  }
  assert.deepEqual(operationCancelTargets(otherProjectDownload, doing), [])

  const target = runCancelTarget(projectRun)
  assert.equal(isTargetCanceling(target, doing, new Set()), false)
  assert.equal(isTargetCanceling(target, doing, new Set(["run-42"])), true)
  const confirmedDoing = [{ kind: "run", key: "run proj-1 42", run: { ...projectRun, cancel_requested: true } }]
  assert.equal(isTargetCanceling(target, confirmedDoing, new Set()), true)
})

test("runName and workWords label standalone qwen4/ask prompt rewrites cleanly on the machine", async () => {
  const { runName, doingOf } = await loadTs("panels/machines/activity.ts")
  const { workWords } = await loadTs("panels/runs/words.ts")

  const rewriteRun = {
    id: "run-rewrite-9",
    project_id: "proj-1",
    number: 9,
    name: "FIR-9",
    kind: "call",
    status: "in_progress",
    machine_state: "running",
    started_at_ms: 10_000,
    cancel_requested: false,
    target: "_/qwen4/ask",
    created_at_ms: 9_000,
    output: [],
  }

  assert.equal(runName(rewriteRun, new Map()), "Prompt rewrite")
  assert.equal(runName(rewriteRun, new Map([[9, "hero-shot"]])), "hero-shot")
  assert.equal(workWords(rewriteRun, 14_000), "Running · 4s")
  assert.equal(
    workWords({ ...rewriteRun, progress: { stage: "answering", completed: 0, total: 0, bytes_done: 0, bytes_total: 0, step_ms: 0, step_steady_ms: 0, at_ms: 11_000 } }, 14_000),
    "Writing · 4s",
  )

  const machine = {
    name: "h100-pod",
    kind: "rental",
    state: "ready",
    running: 1,
    queued: 0,
    status: {
      runs: [{ id: "run-rewrite-9", state: "running", waiting: "", run: rewriteRun, locked: false }],
      activity: [],
      others: [],
    },
  }
  const doing = doingOf(machine, "proj-1", false)
  assert.equal(doing.length, 1)
  assert.equal(doing[0].kind, "run")
  assert.equal(doing[0].run.id, "run-rewrite-9")
})


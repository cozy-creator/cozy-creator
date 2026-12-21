import { expect, test } from "@playwright/test"
import { randomInt } from "node:crypto"
import fs from "node:fs"
import path from "node:path"
import {
  createScratchProject, GPU_MACHINE, PageHealthGuard, resolveEvidenceDir, runCozy, StepScreenshots, VIDEO_TOOL,
} from "../harness"
import {
  assertBrowserKeyframesValid, assertComposedCutTake, assertGeneratedTakeAndRunMatch, assertMediaInspection,
  assertRenderNdjsonClean, buildVideoShotYaml, captureLivePlaybackKeyframes, copyArtifactIfPresent,
  extractSeekedVideoKeyframes, type InspectReport, type NodesGetResponse, type RunRecord, verifyVideoPlaysForward,
} from "../video-verify"
import { runVlmVisualJudge } from "../vlm-judge"

const SHOT_PROMPT =
  "Bright sunlit blue sky over turquoise ocean waves crashing continuously against a red-and-white coastal lighthouse on dark cliff rocks, smooth tracking shot, roaring surf audio"

// Semantic prompt anchors that must survive prompt binding and any prompt enhancer.
// Rejects empty prompts, unrelated prompts (e.g. smiling woman), and garbage token outputs (#5054).
const SHOT_ANCHOR_GROUPS: string[][] = [
  ["lighthouse", "beacon"],
  ["ocean", "sea", "wave", "waves", "surf", "coast", "coastal", "shore"],
  ["rock", "rocks", "cliff", "cliffs", "sunlit", "sun", "sky", "daylight", "bright"],
]

const CUT_FPS = 24
const CUT_OUT_FRAMES = 36

function resolveSeed(): number {
  const raw = process.env.COZY_JOURNEY_SEED?.trim()
  if (!raw) return randomInt(1, 2_147_483_647)
  const parsed = Number.parseInt(raw, 10)
  if (!Number.isSafeInteger(parsed) || parsed < 0) throw new Error(`Invalid COZY_JOURNEY_SEED: ${JSON.stringify(raw)}`)
  return parsed
}

test("@gpu UI-4: Video Content, VLM Visual Judge (+ Neg Control), Audio, Motion & Timeline Editor (cozy/edit cut)", async ({ page }, testInfo) => {
  test.setTimeout(480_000)
  const testStartedAtMs = Date.now()
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-4", testInfo)
  const evidenceDir = resolveEvidenceDir("ui-4", testInfo)
  const proj = createScratchProject("ui4_video")

  try {
    runCozy(["machine", "use", GPU_MACHINE], proj.projectDir)
    const seed = resolveSeed()
    const shotPlan = buildVideoShotYaml("shot", VIDEO_TOOL, SHOT_PROMPT, seed)
    runCozy(["apply", "-f", "-"], proj.projectDir, shotPlan.yaml)

    // 1. Render `shot` and verify Calcifer's recorded take + submitted run inputs, model, seed, and zero retired fallbacks.
    assertRenderNdjsonClean(runCozy(["render", "shot", "--on", GPU_MACHINE, "--json"], proj.projectDir), "shot")
    const shotGet = JSON.parse(runCozy(["get", "shot", "--takes", "--full", "--json"], proj.projectDir)) as NodesGetResponse
    const shotTake = shotGet.nodes.shot?.takes?.find((t) => t.number === 1)
    const runLookup = shotTake?.run_id ?? (shotTake?.run != null ? String(shotTake.run) : null)
    if (!runLookup) throw new Error(`Generated shot.1 take is missing run/run_id provenance: ${JSON.stringify(shotTake)}`)
    const shotRun = JSON.parse(runCozy(["run", "show", runLookup, "--full", "--json"], proj.projectDir)) as RunRecord
    const shotProv = assertGeneratedTakeAndRunMatch({
      take: shotTake, run: shotRun, expectedTool: VIDEO_TOOL, expectedMachine: GPU_MACHINE,
      expectedPrompt: SHOT_PROMPT, requiredAnchorGroups: SHOT_ANCHOR_GROUPS, expectedSeed: seed,
      testStartedAtMs, allowMemoized: process.env.COZY_JOURNEY_ALLOW_MEMOIZED === "1", nodeWarnings: shotGet.warnings,
    })

    // 2. Verify real video & audio integrity of delivered `shot.1` MP4 via Calcifer (`cozy inspect`).
    const shotInspect = JSON.parse(runCozy(["inspect", "shot.1", "--frames", "6", "--audio", "--motion", "--json"], proj.projectDir)) as InspectReport
    assertMediaInspection(shotInspect, {
      label: "shot.1", expectedTakeId: shotProv.takeId, expectedSha256: shotProv.sha256,
      minFrames: Math.max(24, Math.floor(shotPlan.expectedDurationS * 12)),
      minDurationS: shotPlan.expectedDurationS * 0.75, maxDurationS: shotPlan.expectedDurationS * 1.35,
      requireAudio: shotPlan.expectAudio,
    })
    const shotSheet = copyArtifactIfPresent(shotInspect.sheet, path.join(evidenceDir, "shot_contact_sheet.png"))
    const shotWave = copyArtifactIfPresent(shotInspect.audio?.waveform, path.join(evidenceDir, "shot_audio_waveform.png"))

    runCozy(["apply", "-f", "-"], proj.projectDir, `cut:\n  kind: edit\n  cozy/edit:\n    fps: ${CUT_FPS}\n    timeline:\n      tracks:\n        - clips:\n            - clip: "<shot.1>"\n              in: 0\n              out: ${CUT_OUT_FRAMES}\n`)

    // 3. Open `shot` in Focus, verify CSP header + exact take sha256 in <video>.src + smooth playback + start/mid/end keyframes.
    const shotResponse = await page.goto(`${proj.url}/nodes/shot`)
    const cspObserved = shotResponse?.headers()["content-security-policy"] ?? null
    const focusView = page.locator("section.focus-viewport")
    await expect(focusView).toBeVisible({ timeout: 25_000 })
    await expect(focusView.locator("video").first()).toBeVisible({ timeout: 25_000 })
    const shotPlayback = await verifyVideoPlaysForward(page, "section.focus-viewport video", {
      playButtonSelector: 'section.focus-viewport button.tl-go[aria-label="Play"]',
      expectedSrcSubstring: shotProv.sha256.replace(/^sha256:/, ""),
      minDurationS: shotPlan.expectedDurationS * 0.75, maxDurationS: shotPlan.expectedDurationS * 1.35, minAdvanceS: 0.15,
    })
    await shots.snap(page, "video_playing")

    const shotFrames = await extractSeekedVideoKeyframes(page, "section.focus-viewport video", evidenceDir, "shot_keyframe")
    assertBrowserKeyframesValid(shotFrames.keyframes, shotFrames.deltas, {
      label: "UI-4 shot.1 browser keyframes", minFrames: 3, requireDaylightColorSanity: true,
    })
    for (const kf of shotFrames.keyframes) await testInfo.attach(`shot_keyframe_${kf.label}`, { path: kf.pngPath, contentType: "image/png" })

    // 4. Open `cut` in VideoEditor, scrub `.tl-scrub`, render `cozy/edit` cut, verify composed MP4 + live playback motion.
    await page.goto(`${proj.url}/nodes/cut`)
    await expect(focusView).toBeVisible({ timeout: 25_000 })
    const scrub = focusView.locator("input.tl-scrub")
    await expect(scrub).toBeVisible({ timeout: 20_000 })
    const scrubBox = await scrub.boundingBox()
    if (!scrubBox) throw new Error("Missing .tl-scrub bounding box")
    await page.mouse.click(scrubBox.x + scrubBox.width * 0.5, scrubBox.y + scrubBox.height / 2)
    await expect.poll(async () => Number(await scrub.inputValue()), { timeout: 10_000 }).toBeGreaterThan(0)
    await shots.snap(page, "timeline_scrubbed")

    const renderBtn = focusView.locator('button.run[aria-label="Render"]')
    if (await renderBtn.isVisible().catch(() => false)) {
      await renderBtn.click()
      await expect(focusView.locator('.takes .take[data-take="1"]')).toBeVisible({ timeout: 120_000 })
    } else {
      assertRenderNdjsonClean(runCozy(["render", "cut", "--json"], proj.projectDir), "cut")
      await page.reload()
      await expect(focusView).toBeVisible({ timeout: 25_000 })
    }

    const cutGet = JSON.parse(runCozy(["get", "cut", "--takes", "--full", "--json"], proj.projectDir)) as NodesGetResponse
    const cutProv = assertComposedCutTake({
      cutTake: cutGet.nodes.cut?.takes?.find((t) => t.number === 1),
      shotTakeId: shotProv.takeId, shotSha256: shotProv.sha256, expectedOutFrames: CUT_OUT_FRAMES,
    })
    const cutInspect = JSON.parse(runCozy(["inspect", "cut.1", "--frames", "6", "--audio", "--motion", "--json"], proj.projectDir)) as InspectReport
    const expectedCutS = CUT_OUT_FRAMES / CUT_FPS
    assertMediaInspection(cutInspect, {
      label: "cut.1", expectedTakeId: cutProv.takeId, expectedSha256: cutProv.sha256,
      minFrames: CUT_OUT_FRAMES - 3, expectedFrames: { target: CUT_OUT_FRAMES, tolerance: 3 },
      minDurationS: expectedCutS - 0.25, maxDurationS: expectedCutS + 0.25, requireAudio: shotPlan.expectAudio,
    })
    const cutSheet = copyArtifactIfPresent(cutInspect.sheet, path.join(evidenceDir, "cut_contact_sheet.png"))
    const cutWave = copyArtifactIfPresent(cutInspect.audio?.waveform, path.join(evidenceDir, "cut_audio_waveform.png"))

    const scrubAfterBox = await scrub.boundingBox()
    if (scrubAfterBox && Number(await scrub.inputValue()) > 10) {
      await page.mouse.click(scrubAfterBox.x + Math.max(4, scrubAfterBox.width * 0.05), scrubAfterBox.y + scrubAfterBox.height / 2)
      await page.waitForTimeout(150)
    }
    const cutPlay = focusView.locator('button.tl-go[aria-label="Play"]')
    await expect(cutPlay).toBeVisible({ timeout: 10_000 })
    await cutPlay.click()
    await page.waitForFunction(() => {
      const v = document.querySelector("section.focus-viewport video") as HTMLVideoElement | null
      return Boolean(v && v.readyState >= 2 && v.videoWidth > 0 && v.videoHeight > 0)
    }, { timeout: 15_000 })
    const cutFrames = await captureLivePlaybackKeyframes(page, "section.focus-viewport video", evidenceDir, "cut_playback", 0.2)
    assertBrowserKeyframesValid(cutFrames.keyframes, cutFrames.deltas, { label: "UI-4 cut.1 live playback", minFrames: 2 })
    for (const kf of cutFrames.keyframes) await testInfo.attach(`cut_playback_${kf.label}`, { path: kf.pngPath, contentType: "image/png" })
    await shots.snap(page, "rendered_cut_playing")

    // 5. Mandatory VLM visual-content judge on rendered `shot.1` + `cut.1` keyframes with negative controls
    //    (wrong-subject prompt on shot.1 AND wrong-subject synthetic checkerboard PNG on SHOT_PROMPT MUST FAIL).
    const shotJudgeImages = [...(shotSheet ? [shotSheet] : []), ...shotFrames.keyframes.map((kf) => kf.pngPath)]
    const cutJudgeImages = [...(cutSheet ? [cutSheet] : []), ...cutFrames.keyframes.map((kf) => kf.pngPath)]
    const vlmVisualJudge = await runVlmVisualJudge({
      machine: GPU_MACHINE, projectDir: proj.projectDir, evidenceDir, targetPrompt: SHOT_PROMPT,
      shotImagePaths: shotJudgeImages, cutImagePaths: cutJudgeImages,
      runCozyCli: (args, cwd) => runCozy(args, cwd), config: { seed },
    })
    await testInfo.attach("vlm_negative_control", { path: vlmVisualJudge.negative_control.negative_image_path, contentType: "image/png" })

    // 6. Persist durable receipt for human/agent visual audit and assert zero CSP/console/page/5xx errors.
    const receiptPath = path.join(evidenceDir, "ui4-content-receipt.json")
    const receipt = {
      schema: "cozy.ui4-content-receipt/2", recordedAt: new Date().toISOString(),
      machine: GPU_MACHINE, videoTool: VIDEO_TOOL, seed, expectedPrompt: SHOT_PROMPT,
      promptMatch: shotProv.promptMatch,
      promptRoundTrip: {
        ...shotProv.promptMatch,
        scopeNote:
          "Verifies Calcifer take + submitted run prompt round-trip integrity (anti-drop/anti-#5054 garbage); " +
          "semantic alignment of rendered video pixels is enforced by vlmVisualJudge + negative_control.",
      },
      vlmVisualJudge,
      run: { id: shotRun.id, number: shotRun.number, target: shotRun.target, machine: shotRun.machine ?? null, execution_ms: shotRun.execution_ms ?? null, memoized: shotRun.memo?.memoized ?? false, warnings: shotRun.warnings ?? [], adjustments: shotRun.adjustments ?? [] },
      shot: { takeId: shotProv.takeId, sha256: shotProv.sha256, playback: shotPlayback, inspect: { frames: shotInspect.frames, duration_s: shotInspect.duration_s, motion: shotInspect.motion, audio: shotInspect.audio ? { ...shotInspect.audio, waveform: shotWave } : null, sheet: shotSheet }, keyframes: shotFrames.keyframes, deltas: shotFrames.deltas },
      cut: { takeId: cutProv.takeId, sha256: cutProv.sha256, expectedOutFrames: CUT_OUT_FRAMES, inspect: { frames: cutInspect.frames, duration_s: cutInspect.duration_s, motion: cutInspect.motion, audio: cutInspect.audio ? { ...cutInspect.audio, waveform: cutWave } : null, sheet: cutSheet }, keyframes: cutFrames.keyframes, deltas: cutFrames.deltas },
      cspObserved,
    }
    fs.writeFileSync(receiptPath, JSON.stringify(receipt, null, 2) + "\n")
    await testInfo.attach("ui4-content-receipt", { path: receiptPath, contentType: "application/json" })
    health.assertClean("UI-4")
  } finally {
    proj.cleanup()
  }
})

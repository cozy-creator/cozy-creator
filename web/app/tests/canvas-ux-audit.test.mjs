import assert from "node:assert/strict"
import test from "node:test"
import { loadTs } from "./_ts_loader.mjs"

test("compactAutoFrom strips angle brackets and role/edit prefixes cleanly without corrupting plain names", async () => {
  const { compactAutoFrom } = await loadTs("canvas/board/presentation.ts")
  assert.equal(compactAutoFrom("<edit:image_1>"), "image_1")
  assert.equal(compactAutoFrom("<EDIT:photo.2>"), "photo.2")
  assert.equal(compactAutoFrom("<plate:image_1>"), "image_1")
  assert.equal(compactAutoFrom("<first-frame:hero>"), "hero")
  assert.equal(compactAutoFrom("<image_1>"), "image_1")
  assert.equal(compactAutoFrom("<edit>"), "edit")
  assert.equal(compactAutoFrom("first frame"), "first frame")
})

test("modelChoiceLabel preserves version decimals and formats ControlNet and IP-Adapter cleanly", async () => {
  const { modelChoiceLabel } = await loadTs("canvas/ModelPicker.tsx")
  assert.equal(modelChoiceLabel("ideogram/ideogram-4-6"), "ideogram / Ideogram 4.6")
  assert.equal(modelChoiceLabel("ideogram/ideogram-4.6"), "ideogram / Ideogram 4.6")
  assert.equal(modelChoiceLabel("ideogram/ideogram-4-6-turbo@1.0.0"), "ideogram / Ideogram 4.6 Turbo")
  assert.equal(modelChoiceLabel("qwen/qwen-image-2.1-turbo"), "qwen / Qwen Image 2.1 Turbo")
  assert.equal(modelChoiceLabel("qwen/qwen-image-2512"), "qwen / Qwen Image 2512")
  assert.equal(modelChoiceLabel("sdxl/sdxl-controlnet-canny"), "sdxl / SDXL ControlNet Canny")
  assert.equal(modelChoiceLabel("sdxl/sdxl-ip-adapter-plus"), "sdxl / SDXL IP-Adapter Plus")
  assert.equal(modelChoiceLabel("ip_adapter"), "IP-Adapter")
  assert.equal(modelChoiceLabel("controlnet"), "ControlNet")
  assert.equal(modelChoiceLabel("alissonerdx/minimax-h3-vfx-edit"), "alissonerdx / Minimax H3 VFX Edit")
  assert.equal(modelChoiceLabel("nrdx/bfs-body-swap-selective-lora"), "nrdx / BFS Body Swap Selective LoRA")
})

test("ToolPanel indefiniteArticle picks a/an correctly for vowel-initial categories and acronyms", async () => {
  const { indefiniteArticle } = await loadTs("canvas/ToolPanel.tsx")
  assert.equal(indefiniteArticle("Image"), "an")
  assert.equal(indefiniteArticle("Upscale Image"), "an")
  assert.equal(indefiniteArticle("Upscale Video"), "an")
  assert.equal(indefiniteArticle("LLM"), "an")
  assert.equal(indefiniteArticle("Audio"), "an")
  assert.equal(indefiniteArticle("Video"), "a")
  assert.equal(indefiniteArticle("Video Timeline"), "a")
  assert.equal(indefiniteArticle("Text"), "a")
})

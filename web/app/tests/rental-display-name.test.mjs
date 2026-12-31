import assert from "node:assert/strict"
import { it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

globalThis.document ??= { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
globalThis.window ??= { addEventListener() {}, removeEventListener() {} }

const root = fileURLToPath(new URL("..", import.meta.url))

it("uses Hub display_name in rental labels and quote offers with slug fallback", async () => {
  const vite = await createServer({ root, configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  try {
    const { offered } = await vite.ssrLoadModule("/src/panels/machines/quote.tsx")
    const { cards, rentingWords } = await vite.ssrLoadModule("/src/panels/machines/words.ts")
    const { dismiss, order, quote: quoteOrder } = await vite.ssrLoadModule("/src/panels/machines/order.ts")

    assert.equal(cards("rtx-pro-6000", 1, "RTX PRO 6000"), "RTX PRO 6000")
    assert.equal(cards("rtx-pro-6000-standard", 1, "RTX PRO 6000 (Standard 2×)"), "RTX PRO 6000 (Standard 2×)")
    assert.equal(cards("rtx-pro-6000-lite", 1, "RTX PRO 6000 (Lite 4×)"), "RTX PRO 6000 (Lite 4×)")
    assert.equal(cards("rtx-pro-6000-standard", 2, "RTX PRO 6000 (Standard 2×)"), "2× RTX PRO 6000 (Standard 2×)")
    assert.equal(cards("rtx-4090"), "RTX 4090")
    assert.equal(cards("rtx-4090", 2), "2× RTX 4090")

    // Empty or whitespace-only display_name falls back cleanly to slug formatting.
    assert.equal(cards("rtx-pro-6000-standard", 1, ""), "RTX PRO 6000 STANDARD")
    assert.equal(cards("rtx-pro-6000-standard", 1, "   \t\n "), "RTX PRO 6000 STANDARD")
    assert.equal(cards("rtx-pro-6000-standard", 2, "  RTX PRO 6000 (Standard 2×)  "), "2× RTX PRO 6000 (Standard 2×)")

    assert.equal(rentingWords("rtx-pro-6000-standard", 1, "RTX PRO 6000 (Standard 2×)"), "Renting an RTX PRO 6000 (Standard 2×)…")
    assert.equal(rentingWords("rtx-pro-6000-lite", 4, "RTX PRO 6000 (Lite 4×)"), "Renting 4× RTX PRO 6000 (Lite 4×)…")
    assert.equal(rentingWords("rtx-4090", 1, "   "), "Renting an RTX 4090…")

    const baseQuote = {
      usd_micros_per_hour: 1_800_000,
      disk_gb: 100,
      expected_hours: 1,
      expected_download_gb: 0,
      expected_total_usd_micros: 1_800_000,
      agreed: { usd_micros_per_hour: 1_800_000 },
      display_name: "RTX PRO 6000 (Standard 2×)",
    }
    assert.equal(offered({ sku: "rtx-pro-6000-standard", gpus: 1, quote: baseQuote }), "RTX PRO 6000 (Standard 2×) at $1.80/h")
    assert.equal(
      offered({ sku: "rtx-4090", gpus: 2, quote: { ...baseQuote, display_name: null, usd_micros_per_hour: 830_000 } }),
      "2× RTX 4090 at $0.83/h",
    )
    assert.equal(
      offered({ sku: "rtx-4090", gpus: 1, quote: { ...baseQuote, display_name: "   ", usd_micros_per_hour: 830_000 } }),
      "RTX 4090 at $0.83/h",
    )

    // Whitespace-only quote.display_name does not clobber a valid initial displayName in order state.
    dismiss()
    const client = {
      rentalQuote: async () => ({ ...baseQuote, display_name: "   " }),
    }
    await quoteOrder(client, { sku: "rtx-pro-6000-standard" }, "  RTX PRO 6000 (Standard 2×)  ")
    assert.equal(order.get().state, "quoted")
    assert.equal(order.get().displayName, "RTX PRO 6000 (Standard 2×)")
    dismiss()
  } finally {
    await vite.close()
  }
})

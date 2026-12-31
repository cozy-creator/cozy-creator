// Two films at once: `own` goes on with its sound, `over` lies on it, silent, from second 2 to 8. node two.mjs <label> <own.mp4> <over.mp4>
import { createRequire } from "node:module"
import http from "node:http"
import fs from "node:fs"
const { chromium } = createRequire(process.cwd() + "/")("playwright-core")
const [label, own, over] = process.argv.slice(2), files = { "/own.mp4": own, "/over.mp4": over }
const server = http.createServer((asked, answer) => {
  const file = files[asked.url]
  if (!file) return answer.writeHead(200, { "content-type": "text/html" }).end("<body style='margin:0;background:#000'></body>")
  const size = fs.statSync(file).size, [, a, b] = /bytes=(\d+)-(\d*)/.exec(asked.headers.range ?? "bytes=0-") ?? [], end = b ? +b : size - 1
  answer.writeHead(206, { "content-type": "video/mp4", "accept-ranges": "bytes", "content-range": `bytes ${a}-${end}/${size}`, "content-length": end - a + 1 })
  fs.createReadStream(file, { start: +a, end }).on("error", () => answer.destroy()).pipe(answer)
}).listen(0)
const at = `http://127.0.0.1:${server.address().port}/`
const browser = await chromium.launch({ channel: "chrome", args: ["--no-sandbox", "--autoplay-policy=no-user-gesture-required"] })
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
for (const way of ["own alone", "let run", "by speed", "by seeking"]) for (const round of [1, 2, 3]) {
  await page.goto(at)
  const said = await page.evaluate(async (way) => {
    const FPS = 24, made = (file, muted) => new Promise((done) => {
      const v = document.createElement("video"); Object.assign(v, { preload: "auto", playsInline: true, muted, src: file })
      v.style.cssText = "position:absolute;left:0;top:0;width:1100px"; document.body.append(v); v.onloadeddata = () => done(v)
    })
    const watched = (v) => { const got = []; const step = (now, meta) => { got.push([performance.now(), meta.mediaTime, meta.presentedFrames]); v.requestVideoFrameCallback(step) }; v.requestVideoFrameCallback(step); return got }
    const own = await made("/own.mp4", false), over = way === "own alone" ? null : await made("/over.mp4", true)
    if (over) over.style.visibility = "hidden"
    const waits = []; own.onwaiting = () => waits.push(own.currentTime)
    const [a, b] = [watched(own), over && watched(over)], off = [], drift = []
    let seeks = 0, began = 0, shown = 0
    await own.play(); await new Promise((ok) => { own.requestVideoFrameCallback(ok) })
    const start = performance.now(), from = own.currentTime
    await new Promise((done) => {
      const tick = () => {
        const now = own.currentTime
        drift.push((now - from) * 1000 - (performance.now() - start))
        if (over && now >= 2 && now < 8) {
          if (!began) { began = performance.now(); void over.play() }
          if (over.style.visibility && over.currentTime > 0) { over.style.visibility = ""; shown = performance.now() }
          const late = now - 2 - over.currentTime
          if (over.style.visibility === "") off.push([now - 2, late])
          if (way === "by speed") over.playbackRate = Math.abs(late) < 0.01 ? 1 : Math.max(0.5, Math.min(2, 1 + late * 2))
          if (way === "by seeking" && Math.abs(late) > 1.5 / FPS && !over.seeking) { over.currentTime = now - 2 + 0.02; seeks++ }
        } else if (over && now >= 8 && !over.paused) { over.pause(); over.style.visibility = "hidden" }
        if (now < 10) requestAnimationFrame(tick); else done()
      }
      tick()
    })
    own.pause()
    const count = (got, one, other) => { const held = got.filter(([, t]) => t >= one && t < other); const gaps = held.slice(1).map((x, i) => x[0] - held[i][0]); return { shown: new Set(held.map(([, t]) => Math.round(t * FPS))).size, of: Math.round((other - one) * FPS), stall: Math.round(Math.max(0, ...gaps)) } }
    const late = off.map(([, x]) => Math.abs(x) * 1000), after = off.filter(([t]) => t > 1.5).map(([, x]) => Math.abs(x) * 1000).sort((x, y) => x - y)
    const q = own.getVideoPlaybackQuality(), p = over?.getVideoPlaybackQuality()
    return { own: count(a, 0, 10), under: count(a, 2, 8), over: b && count(b, 0, 6), first: over && Math.round(shown - began), offMost: Math.round(Math.max(0, ...late)), offLater: Math.round(after[Math.floor(after.length / 2)] ?? 0), offLaterMost: Math.round(after.at(-1) ?? 0), seeks, waits: waits.length, clock: Math.round(Math.max(0, ...drift.map(Math.abs))), dropped: [q.droppedVideoFrames, p?.droppedVideoFrames] }
  }, way)
  const f = (x) => (x ? `${x.shown}/${x.of}, longest still ${x.stall} ms` : "–")
  console.log(`${label} | ${way} ${round} | own ${f(said.own)}; while covered ${f(said.under)} | over ${f(said.over)}, begins after ${said.first} ms | off: most ${said.offMost}, after 1.5 s middle ${said.offLater}, most ${said.offLaterMost} ms; ${said.seeks} seeks | own's clock off by ${said.clock} ms, waited ${said.waits}x | dropped ${said.dropped}`)
}
await browser.close(); server.close()

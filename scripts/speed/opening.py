from lib import *
h = Home()
def profile(g, label):
    """Where the page's own time goes as it opens."""
    g.cdp.send("Profiler.enable"); g.cdp.send("Profiler.setSamplingInterval", {"interval": 250}); g.cdp.send("Profiler.start"); n = len(g.reqs); g.p.reload(wait_until="commit"); at = g.until("window.__i()?.cards().some((c) => c.drawn)", 60000); g.wait(2500); p = g.cdp.send("Profiler.stop")["profile"]
    o = g.js("() => performance.timeOrigin"); print("RESULT", json.dumps(dict(action=f"open again, profiled ({label})", cards=at and round(at - o), long=[(round(a - o), round(b)) for a, b in g.js("() => window.__m.long")])))
    nodes = {x["id"]: x for x in p["nodes"]}; parent = {c: x["id"] for x in p["nodes"] for c in x.get("children", [])}; own = {}
    for i, dt in zip(p["samples"], p["timeDeltas"]): own[i] = own.get(i, 0) + dt / 1000
    self_, incl = {}, {}
    def key(x): c = x["callFrame"]; return (c["functionName"] or "(anon)", c["url"].rsplit("/", 1)[-1][:24], c["lineNumber"], c["columnNumber"])
    for i, ms in own.items():
        self_[key(nodes[i])] = self_.get(key(nodes[i]), 0) + ms; seen = set()
        while i:
            q = key(nodes[i]); incl[q] = incl.get(q, 0) + (ms if q not in seen else 0); seen.add(q); i = parent.get(i)
    src = {}
    def bit(q):
        if not q[1].endswith(".js"): return ""
        if q[1] not in src: src[q[1]] = g.js("async (f) => (await fetch('/assets/' + f)).text()", q[1]).split("\n")
        return src[q[1]][q[2]][max(0, q[3] - 40): q[3] + 110] if q[2] < len(src[q[1]]) else ""
    print("  own time:"); [print(f"   {ms:7.0f} ms", q, "|", bit(q)) for q, ms in sorted(self_.items(), key=lambda kv: -kv[1])[:16]]
    print("  with what it calls:"); [print(f"   {ms:7.0f} ms", q, "|", bit(q)) for q, ms in sorted(incl.items(), key=lambda kv: -kv[1])[:45]]
with sync_playwright() as pw:
    for label, webgl in (("2D", False), ("WebGL on the processor", True)):
        g = Page(pw, h, webgl=webgl, cast=False); g.open(W/"projects/film"); g.wait(4000); profile(g, label)
        for name in ("again", "and again"):
            n = len(g.reqs); g.p.reload(wait_until="commit"); at = g.until("window.__i()?.cards().some((c) => c.drawn)", 60000); g.wait(2500); o = g.js("() => performance.timeOrigin"); rs = g.reqs[n:]
            print("RESULT", json.dumps(dict(action=f"open {name} ({label})", cards=at and round(at - o), requests=len(rs), kb=round(sum(r.get("bytes", 0) for r in rs) / 1000), long=[(round(a - o), round(b)) for a, b in g.js("() => window.__m.long")])))
            for r in rs[:44]: print("   ", f"{r['at']-o:7.0f}", f"{r.get('ms', -1):6.0f} ms", f"{r.get('bytes', 0)/1000:8.1f} kB", r["m"], r["u"][:120], r.get("status"))
        g.close()

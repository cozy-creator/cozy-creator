"""cl-1762: the Hub is gone, Cozy starts anew, and the first render and `cozy run` have everything here. BUDGET 60 and 200 GB: only below 100 is there a question to spare."""
import signal, socket
from floor_page import *
s = Page(300, boat=FLUX, pier=FLUX); p, h = s.page, s.h
HOSTS = ("tensorhub.com", "api.tensorhub.com", "www.tensorhub.com", "cdn.tensorhub.com")
f = h.dir / ".cozy/config.toml"; f.write_text(f.read_text() + ("" if "[calcifer]" in f.read_text() else "\n[calcifer]\n")); f.write_text(f.read_text().replace("[calcifer]\n", "[calcifer]\ndiagnostics = true\n", 1))
def over(n, secs):
    t = time.time()
    while time.time() - t < secs:
        if len([r for r in s.runs() if r[1] not in ("queued", "in_progress")]) >= n: return True
        time.sleep(.25)
    return False
def anew():
    h.kill(signal.SIGTERM); t = time.time(); h.start(); p.goto(s.p.cozy("open", "--json").json()["url"]); p.locator(".canvas-root").wait_for(timeout=120000); s.base = p.url.split("?")[0].rstrip("/"); say(f"Cozy anew, its page after {time.time() - t:.1f} s")
def cut(how):
    subprocess.run(["sudo", "nft", "delete", "table", "inet", "gone"], capture_output=True)
    for c in ("add table inet gone", "add chain inet gone out { type filter hook output priority 0 ; }"): subprocess.run(["sudo", "nft", c], check=True)
    for host in HOSTS:
        try: found = {(fam, a[0]) for fam, _, _, _, a in socket.getaddrinfo(host, 443, proto=6)}
        except OSError as e: say(host, e); continue
        for fam, ip in found: subprocess.run(["sudo", "nft", f"add rule inet gone out {'ip6' if fam == socket.AF_INET6 else 'ip'} daddr {ip} {how}"], check=True)
    r = subprocess.run(["curl", "-s", "-m", "5", "-o", "/dev/null", "-w", "%{http_code}", "https://tensorhub.com"], capture_output=True, text=True); check(f"the Hub is gone ({how})", r.returncode != 0, r.stdout)
def logs(since):
    for g in list((h.dir / ".cozy").rglob("*.log*")) + [g for g in s.p.dir.rglob("*") if "diagnostics" in str(g) and g.is_file()]:
        for line in g.read_text(errors="replace").splitlines():
            if since <= line[:19] and any(w in line for w in ("quote ", "estimate", "Hub", "hub", "waits", "goes to", "isn't planned")): print("   LOG", line[:420])
now = lambda: time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
say(said(h.cozy("config", "set", "machine.models_budget", "200GB"))); s.box("boat"); s.render(); check("its models came", over(1, 600)); say({k: round(v["total_bytes"] / 1e9, 1) for k, v in held(h).items()}, s.runs()[:1])
for how, gb in (("drop", "60GB"), ("drop", "200GB"), ("reject", "60GB")):
    say("=" * 20, "the Hub's packets:", how, "| budget", gb); cut(how); say(said(h.cozy("config", "set", "machine.models_budget", gb))[:80]); since = now(); anew(); n = len(s.runs())
    s.box("boat"); t = time.time(); s.render(); words = seen = ""
    while time.time() - t < 240 and not over(n + 1, .3):
        words = words or s.says(); at = " | ".join(w for w in p.locator(".focus-viewport").first.inner_text().split("\n") if w.strip())[:160]
        if at != seen: say(f"  {time.time() - t:5.1f} s, the box:", at); seen = at
    got = s.runs(); say(f"first render: over after {time.time() - t:.1f} s:", got[:1], "| asked:", words); s.shot(f"dead-{how}-{gb}"); check(f"the first render goes on ({how}, {gb})", len(got) > n and "CUDA device" in got[0][2] and not words, (got[:2], words))
    logs(since); since = now(); anew(); t = time.time(); o = s.p.cozy("run", "flux.3-klein/image", "prompt=a wooden boat", "--no-enhance"); say(f"first cozy run: {time.time() - t:.1f} s ::", said(o)[-420:]); check(f"so does the first cozy run ({how}, {gb})", "CUDA device" in said(o), said(o)); logs(since)
subprocess.run(["sudo", "nft", "delete", "table", "inet", "gone"]); s.end()

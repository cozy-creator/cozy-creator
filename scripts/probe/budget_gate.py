"""cl-1762: the question where a model's bytes would begin to come. A model from Hugging Face, whose size no plan knows, and Auto, below 100 GB."""
from floor_page import *
FAR = {"kind": "image", "rewriter": "off", "flux.3-klein/image": {**PROMPT, "model": "hf://black-forest-labs/FLUX.2-klein-4B/flux-2-klein-4b.safetensors"}}
AUTO = {"kind": "image", "rewriter": "off", "cozy/auto": PROMPT}
s = Page(300, boat=FLUX, far=FAR, any=AUTO); p, h = s.page, s.h
def gone(): return sum(f.stat().st_blocks for f in (s.vol.at / "store").rglob("*") if f.is_file()) * 512 / 1e9
def asks(name, secs):
    """The question of box `name`, if it comes."""
    b, t = p.get_by_role("button", name=re.compile("^(Download .* and render|OK, render)")), time.time()
    while time.time() - t < secs:
        if b.count(): words = s.says(); say(name, "asks ::", words); s.shot(f"gate-{name}"); return words, b.first
        time.sleep(1)
    say(name, "doesn't ask ::", s.says(), "|", s.runs()[:3]); s.shot(f"gate-{name}-none"); return "", None
def over(n, secs=900):
    t = time.time()
    while time.time() - t < secs:
        if len([r for r in s.runs() if r[1] not in ("queued", "in_progress")]) >= n: return True
        time.sleep(2)
    return False
far = FAR["flux.3-klein/image"]["model"]
o = s.p.cozy("run", "flux.3-klein/image", "prompt=a wooden boat", "--no-enhance", "--model", f"model={far}"); words = said(o); say("cozy run ::", words)
check("a script stops and names the command", o.code != 0 and "cozy config set machine.models_budget" in words, words); check("nothing came for it", gone() < 0.3, f"{gone():.2f} GB")
# A terminal's render of a box that Auto chooses for, with nothing set: nobody is there to press anything.
o = s.p.cozy("render", "any", timeout=150); say("cozy render ::", o.code, said(o)); check("a terminal's render ends too and names the command", o.code not in (0, "timeout") and "cozy config set machine.models_budget 100GB" in said(o), o.code); check("and nothing came for it", gone() < 0.3, f"{gone():.2f} GB")
say(said(h.cozy("config", "set", "machine.models_budget", "60GB"))); s.box("boat"); s.render(); words, b = asks("boat", 90); b and b.click(); n = len(s.runs())
over(n + 1); before = gone(); say("here", {k: round(v["total_bytes"] / 1e9, 1) for k, v in held(h).items()}, f"{before:.1f} GB", s.runs()[:3])
# The Hub is gone, silently: its packets are dropped. What's here renders all the same, and asks nothing.
import socket
HOSTS = ("tensorhub.com", "api.tensorhub.com", "www.tensorhub.com")
def hub(cut):
    if not cut: subprocess.run(["sudo", "nft", "delete", "table", "inet", "gone"]); return
    subprocess.run(["sudo", "nft", "add table inet gone"], check=True); subprocess.run(["sudo", "nft", "add chain inet gone out { type filter hook output priority 0 ; }"], check=True)
    for host in HOSTS:
        try: found = {(f, a[0]) for f, _, _, _, a in socket.getaddrinfo(host, 443, proto=6)}
        except OSError as e: say(host, e); continue
        for f, ip in found: subprocess.run(["sudo", "nft", f"add rule inet gone out {'ip6' if f == socket.AF_INET6 else 'ip'} daddr {ip} drop"], check=True)
    r = subprocess.run(["curl", "-s", "-m", "5", "-o", "/dev/null", "-w", "%{http_code}", "https://" + HOSTS[0]], capture_output=True, text=True); say("the Hub answers:", r.stdout, "exit", r.returncode); check("the Hub is gone", r.returncode != 0)
hub(True); n = len(s.runs()); t = time.time(); s.box("boat"); s.render(); words, b = "", None
while time.time() - t < 240 and len([r for r in s.runs() if r[1] not in ("queued", "in_progress")]) <= n:
    words = words or s.says(); time.sleep(.5)
got = s.runs(); say(f"without a Hub it was over after {time.time() - t:.0f} s:", got[:1], "| asked:", words); s.shot("gate-no-hub"); check("without a Hub what's here goes on, and nothing asks", len(got) > n and "CUDA device" in got[0][2] and not words, (got[:2], words))
t = time.time(); o = s.p.cozy("run", "flux.3-klein/image", "prompt=a wooden boat", "--no-enhance"); say(f"cozy run without a Hub, {time.time() - t:.0f} s ::", said(o)[-400:]); check("so does cozy run", "CUDA device" in said(o), said(o)); hub(False)
s.box("far"); s.render(); words, b = asks("far", 180); say(f"{gone():.1f} GB", s.runs()[:4])
check("a model from Hugging Face is asked for", re.search(r"Download (8|7\.\d|\d\d)", words), words); check("and named", "FLUX.2 Klein" in words, words); check("nothing of it came before the word", gone() < before + 0.3, f"{gone():.1f} GB after {before:.1f}")
if b:
    ran_before = len(s.runs()); b.click(); over(ran_before + 1, 600); time.sleep(3); say("after the word", s.says(), s.runs()[:4], f"{gone():.1f} GB")
    again, _ = asks("far-again", 15); check("one word is enough", not again, again)
# A full budget, its normal state: a model from elsewhere makes room like any other.
s.h.cozy("config", "set", "machine.models_budget", "22GB"); time.sleep(4); had = held(h); o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=s.p.dir, env=h.env(), input=json.dumps({"other": {"kind": "image", "rewriter": "off", "flux.3-klein/image": {**PROMPT, "model": "hf://stabilityai/sdxl-turbo/sd_xl_turbo_1.0_fp16.safetensors"}}}), text=True, capture_output=True); say("other", o.returncode, (o.stdout + o.stderr)[-200:]); say("here", {k: round(v["total_bytes"] / 1e9, 1) for k, v in had.items()}, f"{gone():.1f} GB of 22")
s.box("other"); s.render(); words, b = asks("other", 120); n = len(s.runs()); b and b.click(); over(n + 1, 400); time.sleep(3); now = held(h); say("after", {k: round(v["total_bytes"] / 1e9, 1) for k, v in now.items()}, f"{gone():.1f} GB", s.runs()[:2], s.says())
check("room was made for it", b is not None and "machine_disk_full" not in str(s.runs()[0]) and "more room" not in s.runs()[0][2] and set(had) - set(now) and gone() < 22.5, (s.runs()[0], sorted(now)))
s.h.cozy("config", "set", "machine.models_budget", "60GB"); time.sleep(4)
before = gone(); s.box("any"); s.render(); words, b = asks("auto", 180); check("Auto asks for Qwen4 first", "Qwen4" in words, words); check("nothing of it came before the word", gone() < before + 0.3, f"{gone():.1f} GB after {before:.1f}")
if b:
    b.click(); t = time.time()
    while time.time() - t < 900 and s.coming() or time.time() - t < 60: time.sleep(3)
    say("after the word", s.says(), s.runs()[:4], f"{gone():.1f} GB", {k: round(v["total_bytes"] / 1e9, 1) for k, v in held(h).items()}); s.shot("gate-auto-after")
    check("Qwen4 came", gone() > before + 3, f"{gone():.1f} GB"); say("then", asks("auto-again", 20)[0])
o = s.p.cozy("run", "qwen-image-2/image", "prompt=a wooden boat", "--no-enhance", timeout=60); say("cozy run below 100 GB ::", said(o))
s.end()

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
say(said(h.cozy("config", "set", "machine.models_budget", "60GB"))); s.box("boat"); s.render(); words, b = asks("boat", 90); b and b.click(); n = len(s.runs())
over(n + 1); before = gone(); say("here", {k: round(v["total_bytes"] / 1e9, 1) for k, v in held(h).items()}, f"{before:.1f} GB", s.runs()[:3])
s.box("far"); s.render(); words, b = asks("far", 180); say(f"{gone():.1f} GB", s.runs()[:4])
check("a model from Hugging Face is asked for", re.search(r"Download (8|7\.\d|\d\d)", words), words); check("and named", "FLUX.2 Klein" in words, words); check("nothing of it came before the word", gone() < before + 0.3, f"{gone():.1f} GB after {before:.1f}")
if b:
    ran_before = len(s.runs()); b.click(); over(ran_before + 1, 600); time.sleep(3); say("after the word", s.says(), s.runs()[:4], f"{gone():.1f} GB")
    again, _ = asks("far-again", 15); check("one word is enough", not again, again)
before = gone(); s.box("any"); s.render(); words, b = asks("auto", 180); check("Auto asks for Qwen4 first", "Qwen4" in words, words); check("nothing of it came before the word", gone() < before + 0.3, f"{gone():.1f} GB after {before:.1f}")
if b:
    b.click(); t = time.time()
    while time.time() - t < 900 and s.coming() or time.time() - t < 60: time.sleep(3)
    say("after the word", s.says(), s.runs()[:4], f"{gone():.1f} GB", {k: round(v["total_bytes"] / 1e9, 1) for k, v in held(h).items()}); s.shot("gate-auto-after")
    check("Qwen4 came", gone() > before + 3, f"{gone():.1f} GB"); say("then", asks("auto-again", 20)[0])
o = s.p.cozy("run", "qwen-image-2/image", "prompt=a wooden boat", "--no-enhance", timeout=60); say("cozy run below 100 GB ::", said(o))
s.end()

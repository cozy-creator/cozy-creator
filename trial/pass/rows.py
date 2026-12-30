"""rows.py <cozy> <folder> <part>...: one fresh start of Cozy. load: every model once, and the people and the clip the other parts use. core: B1. film, edits: B2. six: B3 (under 6 GiB)."""
from common import *
SQUARE = ("megapixels:=1", "aspect_ratio=1:1", "--no-enhance"); KLEIN, QWEN, H3, EDIT = ("_/" + FN[k] for k in ("klein", "qwen_image", "film", "film_edit")); FAST = ("turbo:=true", "--lane", "int8", "--no-enhance")
PEOPLE = {"beekeeper": "Full-body photograph of a woman of about forty-five with a short grey bob and a canvas beekeeper's jacket, standing, plain light background.",
          "cellist": "Full-body photograph of a tall man of about thirty with a black ponytail in a plum-coloured velvet jacket, standing, plain light background.",
          "glazier": "Full-body photograph of a man of about sixty with a bald head, a grey moustache and orange overalls, standing, plain light background."}
SCENE = "A ropemaker of about seventy with a white crew cut and a mustard cardigan twists hemp in a long wooden shed, dust in the light of a row of small windows, photograph."
CLIP = "The woman of <a> walks along a row of beehives at the edge of a meadow, stops and lifts a lid, bees around her. Medium shot, bright morning, the camera walks beside her."
FILM = "A tram conductor, a woman in her thirties with a red cap and round glasses, walks through an old wooden tram, holds on to a leather strap, checks a ticket and looks out at the rain. Medium shot, the camera moves slowly backwards in front of her, wheels on rails, soft bell."
LOG = "A lock keeper's book. " + " ".join(f"Day {i}: {(i * 7) % 11 + 1} barges, water at {(i * 13) % 17 + 180} cm, gate open for {(i * 5) % 9 + 6} hours." for i in range(1, 121))
def asks(what, chat, question, most):
    if left() < 45: return row(what, not_run=f"{left():.0f} s left")
    chat.append(dict(role="user", text=question)); f = OUT / "ask.json"; f.write_text(json.dumps(dict(messages=chat, thinking=False, max_tokens=most, temperature=0))); a = time.time(); p = cozy("run", "_/" + FN["ask"], "--input", f, "--on", "local", "--json", "--full", "-y"); b = time.time(); v = dig(lines(p.stdout)[::-1], "timing", "usage")
    if not v: return row(what, ok=False, why=why(p))
    t, u = v["timing"], v["usage"]; words = (v.get("texts") or [v.get("text") or ""])[0]; chat.append(dict(role="assistant", text=words))
    return row(what, ok=bool(words), ran=round(((t.get("ttft_ms") or 0) + (t.get("decode_ms") or 0)) / 1000, 2), wall=round(b - a, 2), first=round((t.get("ttft_ms") or 0) / 1000, 2), per_s=round(1000 * (u["completion_tokens"] - 1) / max(t.get("decode_ms") or 1, 1), 1), mib=peak(a, b), sha=[hashlib.sha256(words.encode()).hexdigest()[:12]], said=words[:160])
say(cozy("--version", at=OUT).stdout.strip(), *PARTS, f"{left():.0f} s"); cozy("config", "set", "machine.models_budget", "500GB", "-y", at=OUT, quiet=True)
if "six" in PARTS: cozy("config", "set", "machine.gpu_memory_limit", "6GiB", at=OUT)
new(); cozy("machine", "use", "local")
for PART in PARTS:
    if PART == "load":
        def gets(m): a = time.time(); p = cozy("model", "install", *m.split(), "--on", "local", "-y", most=1500); say("model", m, "exit", p.returncode, round(time.time() - a), "s")
        got = [threading.Thread(target=gets, args=(m,)) for m in (Path(__file__).parent / "models").read_text().splitlines() if m.strip()]; [t.start() for t in got]; [t.join() for t in got]
        for i, (name, words) in enumerate(PEOPLE.items()): makes(f"person {name}", QWEN, f"prompt={words}", f"seed:={3100 + i}", "megapixels:=1", "aspect_ratio=3:4", "--no-enhance", needs=30, keep=name)
        makes("warm klein", KLEIN, f"prompt={SCENE}", "seed:=3110", *SQUARE, keep="scene"); makes("clip", H3, *refs(CLIP, ("beekeeper", None)), "seed:=3111", "duration_s:=5", "aspect_ratio=16:9", *FAST, needs=90, keep="clip")
        a = time.time(); n = 0 # the whole store once into the system's cache, so that no side reads it first
        for f in (HOME / "store").rglob("*"):
            if f.is_file() and left() > 60:
                with open(f, "rb") as r:
                    while b := r.read(16 << 20): n += len(b)
        say(f"read {n / 1e9:.0f} GB in {time.time() - a:.0f} s"); missing = [x for x in (*PEOPLE, "scene", "clip") if not given(x).exists()]; say("LOADED" if not missing else f"!! MISSING {missing}")
    if PART == "core":
        for i in range(2): makes(f"klein text {i}", KLEIN, f"prompt={SCENE}", f"seed:={3200 + i}", *SQUARE)
        makes("klein edit", KLEIN, *refs("The same shed as in <a>, at night by lantern light, and the cardigan is dark green.", ("scene", "edit")), "seed:=3203", "megapixels:=1", "--no-enhance")
        makes("klein two people", KLEIN, *refs("The woman of <a> and the man of <b> carry a rolled carpet down a stairwell.", ("beekeeper", None), ("cellist", None)), "seed:=3204", *SQUARE)
        makes("qwen-image text", QWEN, f"prompt={SCENE}", "seed:=3205", "turbo:=true", *SQUARE); makes("qwen-image edit", QWEN, *refs("The man of <a> now holds a pane of green glass under his arm.", ("glazier", "edit")), "seed:=3206", "turbo:=true", "megapixels:=1", "--no-enhance")
        chat = []; asks("qwen4 first question", chat, LOG + "\n\nOn which days did most barges come? Two sentences.", 80); asks("qwen4 long answer", chat, "Now write the lock keeper's letter to a sister about these days, about 200 words.", 320)
    if PART == "film": makes("h3 15 s", H3, f"prompt={FILM}", "seed:=3300", "duration_s:=15", "aspect_ratio=16:9", *FAST, needs=200)
    if PART == "edits":
        makes("h3 character swap", EDIT, *refs("Replace the woman in the clip with the man of <a>.", ("glazier", None)), "seed:=3301", "edit=character_swap", "--file", f"plate={given('clip')}", *FAST, needs=120)
        makes("h3 edit", EDIT, "prompt=Make it late autumn: brown grass, bare trees, mist over the meadow.", "seed:=3302", "edit=vfx_edit", "--file", f"plate={given('clip')}", *FAST, needs=120)
    if PART == "six":
        makes("6 GiB klein edit", KLEIN, *refs("The same shed as in <a>, under deep snow light from the windows.", ("scene", "edit")), "seed:=3400", "megapixels:=2", "--no-enhance")
        makes("6 GiB qwen-image edit, 40 steps", QWEN, *refs("The man of <a> looks to the left and smiles, close portrait.", ("glazier", "edit")), "seed:=3401", "turbo:=false", "megapixels:=2", "aspect_ratio=1:1", "--no-enhance", needs=100)
if e := errors(): say("LOGS", json.dumps(e))
say("over")

"""cl-1762: a person's own files leave less than Cozy's reserve free. Does a render whose models are all here cost another model, and does anybody hear of it?"""
from floor_lib import *
import base64, wasmtime
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGM4kWIEAANWAV/oF4RSAAAAAElFTkSuQmCC")
OLD, FLUX = "cyberdelia/cyberrealistic-xl", ["flux.3-klein/image", "prompt=a wooden sailing boat"]
for side in [side for side in ("rc", "mine") if Path(os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]).exists()]:
    h = Home(f"home-{side}", os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]); vol = Vol(T / f"disk-{side}", 500); store = vol.at / "store"; h.cozy("config", "set", "machine.store", store); vol.leave(120); h.start(); p = Project(h, f"boats-{side}", True)
    o = h.cozy("model", "install", OLD, "--on", "local", "--json"); check(f"{side}: {OLD} is here", o.code == 0, o); at = time.time() - 40 * 86400
    for f in (store / "uses").iterdir(): f.is_file() and not f.name.startswith(".") and os.utime(f, (at, at))
    run = lambda: (p.cozy("run", *FLUX, "--no-enhance", "--on", "local", "--json", timeout=600), max(p.runs() or [{}], key=lambda r: r.get("number", 0)))[1]
    r = run(); say(f"{side}: its models are fetched:", r.get("status"), (r.get("reason") or {}).get("message", "")[:120], {k: round(v["total_bytes"] / 1e9, 1) for k, v in held(h).items()}); had = sorted(held(h)); check(f"{side}: both are here", OLD in had and len(had) > 1, had)
    pkg = T / f"paint-{side}" / "paint"; pkg.mkdir(parents=True); (pkg / "module.wasm").write_bytes(bytes(wasmtime.wat2wasm((HERE / "paint.wat").read_text()))); two = ", ".join(f'{{ name = "{n}", type = {{ asset = "image" }}, wire = "optional" }}' for n in ("file", "other"))
    (pkg / "cozy.toml").write_text(f'[package]\nname = "journeys/paint-{side}"\nversion = "0.1.0"\nsummary = "Paints"\n\n[[functions]]\nname = "paint"\naccelerator = false\n[functions.request]\nfields = [{{ name = "input", type = "str", wire = "required" }}, {two}]\n[functions.result]\nfields = [{{ name = "image", type = {{ asset = "image" }} }}]\n'); o = h.cozy("package", "build", pkg, "--json"); check(f"{side}: the package is built", o.code == 0, o)
    given = []
    for n in (1, 2):
        f = T / f"large-{side}-{n}.png"; f.write_bytes(PNG + bytes([n]) * 64); os.truncate(f, 2_000_000_000); given.append(f)
    h.kill(); h.start(); vol.leave(6); o = p.cozy("run", f"{pkg}/paint", "input=one", "--file", f"file={given[0]}", "--file", f"other={given[1]}", "--json", timeout=300); now = sorted(held(h)); say(f"{side}: two files of 2 GB for one run, no engine running before, 6 GB free: exit {o.code}", "" if o.code == 0 else (o.out + o.err)[-400:], "models here:", now, f"{vol.free():.1f} GB free")
    if side == "mine": check("both files arrive, and no model went for them", o.code == 0 and now == had, (o, had, now))
    h.kill(); h.start(); vol.leave(6); r = run(); say(f"{side}: with 6 GB free it runs again:", r.get("status"), (r.get("reason") or {}).get("message", "")[:160], "warnings:", r.get("warnings")); time.sleep(3); now = sorted(held(h)); log = [l.strip()[-200:] for f in (h.dir / ".cozy").rglob("*.log*") if f.is_file() for l in f.read_text(errors="replace").splitlines() if "evicted" in l]; say(f"{side}: here now:", now, f"{vol.free():.1f} GB free", "log:", log[-3:])
    if side == "mine": check("no model went", now == had, (had, now))
    else: say("on the RC", "one went, and the render says nothing of it" if now != had and not r.get("warnings") else "nothing went")
    h.kill(); subprocess.run(["sudo", "umount", "-l", str(vol.at)]); vol.image.unlink()
finish()

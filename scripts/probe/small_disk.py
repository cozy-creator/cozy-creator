"""cl-1522: a project on a small disk of its own, and on one that's nearly full. Does a run with 930 bytes of input go, what does it say while it can't, and does it go on once there's room?"""
import floor_lib
from floor_lib import *
class Small(Vol):
    def __init__(s, at, mb):
        s.at, s.image = at, T / f"{at.name}-{mb}.ext4"; at.mkdir(parents=True, exist_ok=True); subprocess.run(["truncate", "-s", f"{mb}M", str(s.image)], check=True); sudo("mkfs.ext4", "-q", "-m", "0", s.image); sudo("mount", "-o", "loop", s.image, at); sudo("chown", os.getuid(), at)
    def end(s): sudo("fuser", "-km", s.at) if False else None; time.sleep(.5); subprocess.run(["sudo", "umount", "-l", str(s.at)])
shutil.copytree(HERE, T / "src", dirs_exist_ok=True); d = T / "pkg"; d.mkdir(); shutil.copy(HERE / "one.wasm", d / "module.wasm") if False else None
for side in [side for side in ("rc", "mine") if Path(os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]).exists()]:
    h = Home(f"home-{side}", os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]); h.start()
    if not (d / "module.wasm").exists(): subprocess.run([sys.executable, "-c", f"import wasmtime; open({str(d / 'module.wasm')!r}, 'wb').write(wasmtime.wat2wasm(open({str(HERE / 'echo.wat')!r}).read()))"], check=True); (d / "cozy.toml").write_text('[package]\nname = "journeys/echo"\nversion = "0.1.0"\nsummary = "Answers its request"\n\n' + "".join(f'[[functions]]\nname = "{n}"\naccelerator = false\n[functions.request]\nfields = [{{ name = "input", type = "str", wire = "required" }}]\n[functions.result]\nfields = [{{ name = "input", type = "str" }}]\n\n' for n in ("echo", "spin"))); o = h.cozy("package", "build", d, "--json"); check("the package builds", o.code == 0, o); shutil.copy(d / "manifest.json", d / "interface.json")
    for kind in ("encrypted", "plain"):
        for mb in (96, 900):
            shutil.rmtree(T / "projects", ignore_errors=True); vol = Small(T / "projects", mb); tag = f"{side}, {kind}, a disk of {mb} MB"; p = Project(h, f"{side}-{kind}-{mb}", kind == "plain")
            big = T / "big.json"; big.write_text(json.dumps({"input": "y" * 300000}))
            def go(text, wait=30):
                had = max([r["number"] for r in p.runs() or []], default=0); t = time.time(); q = h.popen("run", f"{d}/module.wasm/echo", *(["--input", text] if text == big else [f"input={text}"]), "--json", cwd=p.dir)
                while q.poll() is None and time.time() - t < wait: time.sleep(.2)
                r = next((r for r in p.runs() or [] if r["number"] > had), {}); r or say("    no run; it said:", re.sub(r"\s+", " ", "".join(map(str, q.communicate(timeout=5) or ()))) [-900:] if q.poll() is not None else "still going"); return q, time.time() - t, r
            q, s, r = go("x" * 930); say(f"{tag}: {r.get('status')} after {s:.1f} s", f"{vol.free() * 1000:.0f} MB free", r.get("waiting") or ""); check(f"{tag}: the run is completed", r.get("status") == "completed", (r.get("status"), r.get("waiting"))) if side == "mine" else None
            if q.poll() is None: q.kill(); p.cozy("run", "cancel", r.get("number") or 1)
            if side == "mine" or mb == 900:
                vol.leave(mb / 50 / 1000 / 3); q, s, r = go("y" * 930, 20); say(f"{tag}, {vol.free() * 1000:.1f} MB free: {r.get('status')}", r.get("waiting") or r.get("reason") or ""); check(f"{tag}: nearly full a small run still goes", r.get("status") == "completed", r) if side == "mine" else None; q.poll() is None and q.kill()
                vol.leave(.002); [subprocess.run(["dd", "if=/dev/zero", f"of={vol.at}/filler-{n}", f"bs={n}"], capture_output=True) for n in (65536, 4096, 512)]; subprocess.run(["sync"]); q, s, r = go(big, 14); says = r.get("waiting") or r.get("reason"); say(f"{tag}, {vol.free() * 1000:.2f} MB free: {r.get('status')}, it says:", says); held = r.get("status") not in ("completed", "failed") and "disk space" in str(says)
                [f.unlink() for f in vol.at.glob("filler*")]; t = time.time()
                while q.poll() is None and time.time() - t < 60: time.sleep(.3)
                r = (p.runs() or [{}])[0]; say(f"{tag}: with room again: {r.get('status')} after {time.time() - t:.1f} s"); check(f"{tag}: full it waits and says why, and goes on by itself", held and (r.get("status") == "completed" or "wasm_trap" in str(r.get("reason"))), r) if side == "mine" else None; q.poll() is None and q.kill()  # the little module can't take so long a text
            p.lock() if kind == "encrypted" else None; vol.end(); time.sleep(.5)
    h.kill()
finish()

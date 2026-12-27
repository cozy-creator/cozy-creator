"""cl-1522: files on a project's small disk. A run that makes a picture, one that's given one, one of the project's own package; and does a run that waits use up the room it waits for?"""
from floor_lib import *
import wasmtime
class Small(Vol):
    def __init__(s, at, mb): s.at, s.image = at, T / f"{at.name}-{mb}.ext4"; at.mkdir(parents=True, exist_ok=True); subprocess.run(["truncate", "-s", f"{mb}M", str(s.image)], check=True); sudo("mkfs.ext4", "-q", "-m", "0", s.image); sudo("mount", "-o", "loop", s.image, at); sudo("chown", os.getuid(), at)
    def end(s): time.sleep(.5); subprocess.run(["sudo", "umount", "-l", str(s.at)])
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGM4kWIEAANWAV/oF4RSAAAAAElFTkSuQmCC")
def built(h, d, name):
    d.mkdir(parents=True); (d / "module.wasm").write_bytes(bytes(wasmtime.wat2wasm((HERE / "paint.wat").read_text())))
    (d / "cozy.toml").write_text(f'[package]\nname = "journeys/{name}"\nversion = "0.1.0"\nsummary = "Paints"\n\n[[functions]]\nname = "paint"\naccelerator = false\n[functions.request]\nfields = [{{ name = "input", type = "str", wire = "required" }}, {{ name = "file", type = {{ asset = "image" }}, wire = "optional" }}]\n[functions.result]\nfields = [{{ name = "image", type = {{ asset = "image" }} }}]\n')
    o = h.cozy("package", "build", d, "--json"); check(f"{name} builds", o.code == 0, o)
def last(p): return max(p.runs() or [{}], key=lambda r: r.get("number", 0))
for side in [side for side in ("rc", "mine") if Path(os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]).exists()]:
    h = Home(f"home-{side}", os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]); h.start(); built(h, T / side / "paint", f"paint-{side}")
    for kind in ("encrypted", "plain"):
        for mb in ((900, 96) if side == "mine" else (900,)):
            shutil.rmtree(T / "projects", ignore_errors=True); vol = Small(T / "projects", mb); p = Project(h, f"{side}-{kind}-{mb}", kind == "plain"); tag = f"{side}, {kind}, {mb} MB, {vol.free() * 1000:.0f} MB free"
            home = p.dir if kind == "plain" else p.view() or p.dir; built(h, Path(home) / "paint-own", "paint-own"); picture = T / f"given-{side}-{kind}-{mb}.png"; picture.write_bytes(PNG + os.urandom(3_000_000))
            for what, args in (("makes a picture", [f"{T}/{side}/paint/paint", "input=one"]), ("is given a picture and makes one", [f"{T}/{side}/paint/paint", "input=two", "--file", f"file={picture}"]), ("is the project's own package's", [f"{home}/paint-own/paint", "input=three"])):
                t = time.time(); o = p.cozy("run", *args, "--json", timeout=40) if True else None; r = last(p); ok = o.code == 0 and r.get("status") == "completed"
                out = [x for x in Path(home).rglob("*.png") if x.stat().st_size > 60]; say(f"{tag}: a run that {what}: exit {o.code}, {r.get('status')} in {time.time() - t:.1f} s", "" if ok else (r.get("waiting") or r.get("reason") or (o.out + o.err)[-400:]), f"{len(out)} pictures in the project")
                if side == "mine": check(f"{tag}: a run that {what} is done and has its picture", ok and out, o)
                if r.get("status") not in ("completed", "failed", "canceled", None): p.cozy("cancel", "--all"); time.sleep(1)
            if side == "mine":
                vol.leave(mb / 100 / 1000); say(f"{tag}: now {vol.free() * 1000:.2f} MB"); q = subprocess.Popen([h.binary, "run", f"{T}/{side}/paint/paint", "input=four", "--file", f"file={picture}", "--json"], cwd=p.dir, env=h.env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(15); frees = []
                while len(frees) < 19: frees.append(round(vol.free() * 1e6)); time.sleep(10)
                r = last(p); say(f"{tag}: it waits:", r.get("status"), r.get("waiting"), "KB free, each 10 s:", frees); check(f"{tag}: waiting takes hardly any of the room", r.get("status") == "queued" and frees[0] - frees[-1] < 100, frees)
                for f in vol.at.glob("filler*"): f.unlink()
                a = time.time()
                while q.poll() is None and time.time() - a < 60: time.sleep(.2)
                check(f"{tag}: it's done {time.time() - a:.1f} s after there was room", q.poll() == 0, last(p))
            p.lock() if kind == "encrypted" else None; vol.end()
    h.kill()
finish()

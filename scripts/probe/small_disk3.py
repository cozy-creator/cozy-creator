"""cl-1522: a project on a small disk of its own, with room, with little and with none. Does a run go, what does it say while it waits, and is it completed once there's room?"""
from floor_lib import *
class Small(Vol):
    def __init__(s, at, mb): s.at, s.image = at, T / f"{at.name}-{mb}.ext4"; at.mkdir(parents=True, exist_ok=True); subprocess.run(["truncate", "-s", f"{mb}M", str(s.image)], check=True); sudo("mkfs.ext4", "-q", "-m", "0", s.image); sudo("mount", "-o", "loop", s.image, at); sudo("chown", os.getuid(), at)
    def end(s): time.sleep(.5); subprocess.run(["sudo", "umount", "-l", str(s.at)])
    def none(s): [f.unlink() for f in s.at.glob("filler*")]; subprocess.run(["sync"]); subprocess.run(["sh", "-c", f"dd if=/dev/zero of={s.at}/filler bs=1M status=none; dd if=/dev/zero of={s.at}/filler2 bs=4k status=none; sync"], capture_output=True)
    def rest(s): subprocess.run(["sh", "-c", f"dd if=/dev/zero of={s.at}/filler3 bs=1M status=none; dd if=/dev/zero of={s.at}/filler4 bs=4k status=none; sync"], capture_output=True)
tally = {}
for side in [side for side in ("rc", "mine") if Path(os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]).exists()]:
    h = Home(f"home-{side}", os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]); h.start(); d = T / "pkg"
    if not (d / "interface.json").exists(): package(h)
    for kind in ("encrypted", "plain"):
        for mb in (96, 900):
            shutil.rmtree(T / "projects", ignore_errors=True); vol = Small(T / "projects", mb); p = Project(h, f"{side}-{kind}-{mb}", kind == "plain"); least = mb / 50
            for room in ("all", 1.5 * least, .5 * least, .8, "none", "none", "again", "drops"):
                tag = f"{side}, {kind}, {mb} MB"
                if room == "none": vol.none()
                elif room == "drops": vol.leave(.0008)
                elif room not in ("all", "again"): vol.leave(room / 1000)
                free = vol.free() * 1000; big = T / "ask.json"; big.write_text(json.dumps({"input": "y" * (930 if room in ("all", "again") else 100000)})); had = max([r["number"] for r in p.runs() or []], default=0); t = time.time()
                q = h.popen("run", f"{d}/module.wasm/echo", "--input", big, "--json", cwd=p.dir); says = []; r = {}; dropped = False
                while time.time() - t < 14:
                    r = next((r for r in p.runs() or [] if r["number"] > had), {}); w = r.get("waiting")
                    if w and w not in says: says.append(w)
                    if room == "drops" and w and "disk" in w and not dropped: vol.rest(); dropped = True; say(f"{tag}: it waits, and the disk has {vol.free() * 1000:.3f} MB left now")
                    if q.poll() is not None or r.get("status") in ("completed", "failed"): break
                    time.sleep(.2)
                went = r.get("status"); said = "" if r else re.sub(r"\s+", " ", "".join(map(str, q.communicate(timeout=5) or ())))[-400:] if q.poll() is not None else "no run yet, and it's still asking"
                for f in vol.at.glob("filler*"): f.unlink()
                subprocess.run(["sync"]); a = time.time()
                while went not in ("completed", "failed") and time.time() - a < 60 and (r or q.poll() is None):
                    r = next((r for r in p.runs() or [] if r["number"] > had), {}); 
                    if r.get("status") in ("completed", "failed"): break
                    time.sleep(.2)
                end = r.get("status"); how = ("went" if went == "completed" else "waited") + ", then " + str(end) if r else "no run"; tally.setdefault((side, room if isinstance(room, str) else "above 2 %" if room > least else "below 2 %"), []).append(how)
                say(f"{tag}, {free:.1f} MB free: {went or 'no run'} at first; {end} {time.time() - a:.1f} s after there was room; it said:", says or said, str(r.get("reason") or "")[:200])
                good = room in ("all", "again", 1.5 * least); refused = room == "none" and not r and ("project.db" in said or "disk is full" in said)
                if side == "mine": check(f"{tag}, {room}, {free:.1f} MB free: " + ("it goes" if good else "the project takes no request, as before" if refused else "it waits, says so, and goes"), refused or end == "completed" and (went == "completed" if good else went != "completed" and any("disk" in x for x in says) and (room != "drops" or dropped)), (went, end, says, said))
                q.poll() is None and q.kill()
            p.lock() if kind == "encrypted" else None; vol.end()
    h.kill()
for k, v in tally.items(): say(k, {w: v.count(w) for w in set(v)})
finish()

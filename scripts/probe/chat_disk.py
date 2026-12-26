"""cl-1743: the same on a slow disk, and in a project with many boxes."""
from chat_disk_base import *
def fill(p, n):
    """`n` boxes of words and drafts, and a chat with many answers is what `ask` makes of it."""
    boxes = {f"note_{i}": {"kind": "text", "text": f"Scene {i}. " + "A street in the rain at night, neon signs. " * 4} for i in range(n // 2)} | {f"draft_{i}": {"kind": "image", "flux.3-klein/image": {"prompt": f"<note_{i}> in a sunlit studio, shot {i}"}} for i in range(n // 2)}
    o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input=json.dumps(boxes), text=True, capture_output=True); check(f"{n} boxes more", o.returncode == 0, (o.stdout[-300:], o.stderr[-300:]))
ALL = [project(True), project(False)]
with sync_playwright() as pw:
    for p in ALL:
        g = Chat(pw, p); g.ask("warm", "Hello.")
        for ms in (0, 20, 100, 200):
            say(f"a write and its sync take {disk(ms):.0f} ms")
            for i in range(3): g.ask(f"disk {ms}", ASKS[i], 120)
        disk(0); g.b.close()
    for n in (150, 400):
        p = ALL[0]; fill(p, n); g = Chat(pw, p); g.ask("warm", "Hello again."); [g.ask(f"{n} boxes more", ASKS[i], 120) for i in range(3)]
        disk(100); [g.ask(f"{n} boxes more, disk 100", ASKS[i], 120) for i in range(3)]; disk(0); g.b.close()
told(); sys.exit(0)

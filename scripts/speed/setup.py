from lib import *
h = Home(); d = media(); say(h.cozy("--version").stdout.strip())
o = h.cozy("open", "--port", "18818", "--json"); say(o.stdout.strip()[-300:])
for name, plain in (("film", False), *((("plain", True),) if os.environ.get("PLAIN") else ())):
    p = h.project(name, plain); fill(h, p, d)
small = h.project("small"); h.cozy("apply", "-f", "-", cwd=small, stdin=json.dumps({f"s_{i}": {"kind": "image", "takes": [{"file": str(d/f"set_{i}.png")}]} for i in range(6)}))
# Every thumbnail made before anything is measured: a person's project has them.
time.sleep(5); prev = None
for _ in range(60):
    load = os.getloadavg()[0]; busy = subprocess.run(["pgrep", "-c", "ffmpeg|ffprobe"], capture_output=True, text=True).stdout.strip()
    if busy == "0" and prev == "0": break
    prev = busy; time.sleep(2)
say("thumbnails made; load", os.getloadavg())

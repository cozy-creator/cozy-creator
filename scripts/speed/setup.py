from lib import *
PLAIN = os.environ.get("ALL") == "plain"; h = Home(); d = media(); say(h.cozy("--version").stdout.strip())
o = h.cozy("open", "--port", "18818", "--json"); say(o.stdout.strip()[-300:])
if not os.environ.get("NOFILM"):
  for name, plain in (("film", PLAIN), *((("plain", True),) if os.environ.get("PLAIN") else ())):
      p = h.project(name, plain); fill(h, p, d)
for name in os.environ.get("DROPS", "drops dropsh").split("+"):
    p = h.project(name, plain=name == "plainp"); h.cozy("apply", "-f", "-", cwd=p, stdin=json.dumps({"pic": {"kind": "image", "takes": [{"file": str(d/"set_1.png")}]}, "pic2": {"kind": "image", "takes": [{"file": str(d/"set_2.png")}]}, "vid": {"kind": "video", "takes": [{"file": str(d/"clip_1.mp4")}]}, "old": {"kind": "image", "takes": [{"file": str(d/"set_3.png")}]}, "note": {"kind": "text", "text": "A street in the rain."}, **{f"draft_{i}": {"kind": "image", **({"rewriter": "off"} if i else {}), "flux.3-klein/image": {"prompt": f"a studio portrait, 35mm film, shot {i}"}} for i in range(4)}}))
small = h.project("small", PLAIN); h.cozy("apply", "-f", "-", cwd=small, stdin=json.dumps({f"s_{i}": {"kind": "image", "takes": [{"file": str(d/f"set_{i}.png")}]} for i in range(6)}))
# Every thumbnail made before anything is measured: a person's project has them.
time.sleep(5); prev = None
for _ in range(60):
    load = os.getloadavg()[0]; busy = subprocess.run(["pgrep", "-c", "ffmpeg|ffprobe"], capture_output=True, text=True).stdout.strip()
    if busy == "0" and prev == "0": break
    prev = busy; time.sleep(2)
say("thumbnails made; load", os.getloadavg())

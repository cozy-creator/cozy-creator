"""cl-1762: two that would fit alone and not together, asked for at once. How much stays free, and what does each say?"""
from floor_lib import *
A, B = ("black-forest-labs/flux-3-klein", ["--lane", "nvfp4"]), ("cyberdelia/cyberrealistic-xl", [])
h = Home("home", os.environ["COZY_MINE"]); vol = Vol(T / "disk", 300); o = h.cozy("config", "set", "machine.store", vol.at / "store"); h.start()
for turn, apart in enumerate((0, 0, .5, 2)):
    vol.leave(50 + 9); least = vol.free(); going = []
    for m, more in (A, B): going.append((m, h.popen("model", "install", m, "--on", "local", "--json", *more), time.time())); time.sleep(apart)
    ends = {}
    while len(ends) < 2 and time.time() - going[0][2] < 400:
        least = min(least, vol.free())
        for m, q, t in going:
            if m not in ends and q.poll() is not None: ends[m] = (q.returncode, round(time.time() - t, 1), re.sub(r"\s+", " ", "".join(map(str, q.communicate())))[-420:])
        time.sleep(.1)
    say(f"{apart} s apart: at least {least:.2f} GB stayed free, {vol.free():.1f} now; held:", {k: round(v["total_bytes"] / 1e9, 1) for k, v in held(h).items()})
    for m, end in ends.items(): say("  ", m, *end)
    check(f"{apart} s apart: 50 GB stay free", least > 49.9, least); check(f"{apart} s apart: one comes", sum(e[0] == 0 for e in ends.values()) == 1, {m: e[0] for m, e in ends.items()})
    for m, _ in (A, B): h.cozy("model", "uninstall", m, "-y")
    subprocess.run(["sync"]); time.sleep(3)
h.kill(); finish()

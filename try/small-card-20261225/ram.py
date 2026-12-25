#!/usr/bin/env python3
"""ram.py <log>: once a second the machine's RAM and the card's memory in MiB, until it's ended. `held` is what the kernel can't take back (all but the files it only keeps for speed). While <log>.guard names a user, that user's Cozy is ended as soon as `held` passes 92% of the limit, before the machine vanishes."""
import json, os, subprocess, sys, time
G = "/sys/fs/cgroup/"; LOG = sys.argv[1]
def num(name):
    try: v = open(G + name).read().strip(); return int(v) if v.isdigit() else None
    except OSError: return None
while True:
    began = time.time(); stat = {}
    try: stat = {k: int(v) for k, v in (l.split() for l in open(G + "memory.stat"))}
    except OSError: pass
    now, most = num("memory.current"), num("memory.max"); mem = {l.split(":")[0]: int(l.split()[1]) >> 10 for l in open("/proc/meminfo")}
    held = now - stat.get("file", 0) + stat.get("shmem", 0) if now is not None else None
    if held is None: held = (mem["MemTotal"] - mem["MemAvailable"]) << 20
    limit = most or mem["MemTotal"] << 20
    card = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split() if os.path.exists("/usr/bin/nvidia-smi") else []
    row = dict(t=time.strftime("%H:%M:%S", time.gmtime()), held=held >> 20, current=now and now >> 20, max=limit >> 20, card=int(card[0]) if card and card[0].isdigit() else None)
    try: who = open(LOG + ".guard").read().strip()
    except OSError: who = ""
    if who and held > 0.92 * limit: row["ended"] = who; subprocess.run(["pkill", "-9", "-u", who, "cozy"])
    print(json.dumps(row), file=open(LOG, "a")); time.sleep(max(0, 1 - (time.time() - began)))

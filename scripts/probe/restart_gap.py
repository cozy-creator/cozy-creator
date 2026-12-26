"""cl-1743: Calcifer is killed 0 to 900 ms after a question is sent, with a message in line right behind it, in steps of a few ms. After the restart, where is each? Gone without a word is the only wrong answer. SHARD=<n>/<of>, PLAIN=1 or 0."""
import collections, threading
from beside_lib import *
shard, of = map(int, os.environ.get("SHARD", "0/1").split("/")); plain = os.environ.get("PLAIN", "1") == "1"; ROUNDS = int(os.environ.get("ROUNDS", "100"))
p = Project(h, "gap", plain); installed(Project(h, "installs", True)) if not plain else installed(p); chatted(p); o = p.cozy("machine", "use", "beside"); check("uses the machine beside", o.code == 0, o)
id_, ends, slow, wrong = p.info["id"], collections.Counter(), [], 0
def where(take, got, walk):
    """What became of the question of take `take`."""
    held = next((v for v in got if v["id"] == take), None)
    if held: return "answered" if not held.get("failure") else "failed: " + str(held["failure"].get("code"))
    w = walk.get("walk", {}); m = next((m for m in w.get("messages", []) if m["key"] == take), None)
    if m: return "not sent" if m.get("goes") == "held" else "in line"
    if any(t["key"] == take for a in w.get("asks", []) for t in a.get("takes", [])): return "asked"
    if any(take in key or (e.get("take") or {}).get("key") == take for key, e in walk.get("pending", {}).items()): return "on its way"
    return "gone"
for i in range(ROUNDS):
    d = 0.7 * (i * of + shard + 0.5) / (ROUNDS * of); first, behind, said = new(), new(), {}
    def sends():
        said["first"] = ask("POST", f"/v1/projects/{id_}/runs", dict(names=["chat"], on=["beside"], question=f"Round {i} of {shard}.", takes=[first])); said["first at"] = time.time() - t
        said["behind"] = ask("POST", f"/v1/projects/{id_}/assets/chat/messages", dict(take=behind, text=f"Behind {i} of {shard}.", after=first, on=["beside"])); said["behind at"] = time.time() - t
    t = time.time(); th = threading.Thread(target=sends); th.start(); time.sleep(max(0, t + d - time.time())); h.kill(signal.SIGKILL); at = time.time() - t; th.join()
    got, walk = rows(p); then = where(first, got, walk), where(behind, got, walk); runs = {k: e.get("run") for k, e in walk.get("pending", {}).items()}; h.start()
    for _ in range(100):
        time.sleep(0.15); got, walk = rows(p); now = where(first, got, walk), where(behind, got, walk)
        if not {"in line", "asked", "on its way"} & set(now): break
    if set(now) != {"answered"}: time.sleep(3); again, walk = rows(p); now = where(first, again, walk), where(behind, again, walk)
    took = [(said.get(k) or [None])[0] for k in ("first", "behind")]; ok = lambda s: s is not None and s < 300
    # A question whose sending was never answered may not be there: its person's page still has it.
    bad = [k for k, s, n in zip(("first", "behind"), took, now) if ok(s) and n != "answered"]
    for k, s, was, n in zip(("first", "behind"), took, then, now): ends[(k, "sent" if ok(s) else "no answer to the sending" if s is None else f"refused {s}", was, n)] += 1
    if bad:
        wrong += 1; say(f"ROUND {i}: killed {at*1000:.0f} ms after it was sent (its sending answered after {said['first at']*1000:.0f}, the other's {said['behind at']*1000:.0f}); then {then} runs {runs}; now {now}; asks {[(a['id'], len(a.get("takes", []))) for a in walk.get('walk', {}).get('asks', [])]} pending {list(walk.get('pending', {}))}"); print(h.cozy("run", "ls", cwd=p.dir).out[:400])
for key, n in sorted(ends.items()): print(f"{n:4}  {key[0]}, {key[1]}, at the kill {key[2]!r}: after the restart {key[3]!r}", flush=True)
check(f"{ROUNDS} kills, {'plain' if plain else 'encrypted'}: every question that was taken is answered", not wrong, f"{wrong} not"); os.killpg(serve.pid, signal.SIGKILL); say(len(RESULTS) - len(FAILS), "of", len(RESULTS), "passed", FAILS[:6]); sys.exit(bool(FAILS))

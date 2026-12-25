"""commands.py <cozy> <commands.jsonl>...: does the real build take each command's input? On a machine without a card, so a run may end for lack of a GPU, but not because of its input.
A line: {"from": …, "args": ["run", …], "input": {…}, "bad": true}; `bad` ones have to be refused, or this check says nothing."""
import json, os, pathlib, re, signal, struct, subprocess, sys, tempfile, time, zlib
COZY, W = os.path.abspath(sys.argv[1]), pathlib.Path(tempfile.mkdtemp()); MOST = float(os.environ.get("MOST", "45"))
def png(p, w=1024, h=1024): c = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d)); p.write_bytes(b"\x89PNG\r\n\x1a\n" + c(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + c(b"IDAT", zlib.compress(b"".join(b"\0" + bytes((x ^ y) & 255 for x in range(w) for _ in "rgb") for y in range(h)))) + c(b"IEND", b""))
png(W / "picture.png")
def cozy(*a, most=MOST, cwd=None):
    p = subprocess.Popen([COZY, *a], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=cwd or W, start_new_session=True); t = time.time()
    try: out = p.communicate(timeout=most)[0]; code = p.returncode
    except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL); out = p.communicate()[0]; code = "still running"
    return code, out, round(time.time() - t, 1)
print(cozy("--version")[1].strip()); print(cozy("new", "p", "--unencrypted", "--no-open", most=120)); P = W / "p"; wrong = []
REFUSED = re.compile(r"unexpected field|unknown field|invalid_input|input_invalid|lane_not_found|lane\.not_found|model_lane|unknown_argument|error\[usage\]|unexpected argument|out of range|must be|not one of|not found|retired|no such|missing", re.I)
for f in sys.argv[2:]:
    for n, line in enumerate(l for l in open(f) if l.strip()):
        c = json.loads(line); a = [x.replace("PICTURE", str(W / "picture.png")) for x in c["args"]]
        if c.get("input") is not None: (W / "in.json").write_text(json.dumps(c["input"])); a += ["--input", str(W / "in.json")] if "--input" not in a else []
        if a[0] == "run" and "--json" not in a: a.append("--json")
        if a[0] == "run" and "--on" not in a: a += ["--on", "local"]
        code, out, took = cozy(*a, cwd=P); m = REFUSED.search(out); ok = bool(m) == bool(c.get("bad")); ok or wrong.append((c["from"], c["args"]))
        print(f"\n{'ok ' if ok else 'BAD'} {pathlib.Path(f).stem} {n} {c['from']}: {' '.join(c['args'])[:230]}\n    exit {code}, {took} s{', refused: ' + m[0] if m else ''}\n    " + "\n    ".join(l[:700] for l in out.strip().splitlines()[-(12 if os.environ.get("ALL") else 3):]), flush=True)
        for r in set(re.findall(r"run-[0-9a-f]{24}", out)): cozy("run", "cancel", r, "-y", cwd=P, most=20)
print("\nRULE:", "no: " + "; ".join(f"{a}: {b}" for a, b in wrong) if wrong else "yes, every command is taken and every bad one refused"); sys.exit(bool(wrong))

"""forward.py make <folder> <boxes> <boxes.json> | same|edited|exactly <folder> <before> <after>: what forward.sh makes, and how it compares"""
import json, os, struct, subprocess, sys, zlib
from pathlib import Path
how, W = sys.argv[1], Path(sys.argv[2])
def png(path, w=96):
    c = lambda t, b: struct.pack(">I", len(b)) + t + b + struct.pack(">I", zlib.crc32(t + b)); path.write_bytes(b"\x89PNG\r\n\x1a\n" + c(b"IHDR", struct.pack(">IIBBBBB", w, w, 8, 2, 0, 0, 0)) + c(b"IDAT", zlib.compress(b"".join(b"\0" + os.urandom(3 * w) for _ in range(w)))) + c(b"IEND", b"")); return str(path)
def film(path, n, s=2): subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate=24:duration={s},hue=h={n * 40}", "-f", "lavfi", "-i", f"sine=frequency={220 + 40 * n}:duration={s}", "-pix_fmt", "yuv420p", "-shortest", str(path)], check=True); return str(path)
if how == "make":
    n, kinds, pics = int(sys.argv[3]), json.load(open(sys.argv[4])), W / "pics"
    put = lambda k, nodes: (W / f"make-{k}.json").write_text(json.dumps(nodes))
    put("1", {f"pic_{i}": {"kind": "image", "description": f"a street in the rain, number {i}: „Straße\", 雨, \n two lines", "takes": [{"file": png(pics / f"{i}-{k}.png")} for k in range(1 + i % 3)]} for i in range(n)})
    put("2", {**{f"film_{i}": {"kind": "video", "description": f"film {i}", "takes": [{"file": film(pics / f"f{i}-{k}.mp4", 3 * i + k)} for k in range(2)]} for i in range(4)}, "words": {"kind": "text", "text": "first line\nsecond line, with <pic_1> and \"quotes\"\n\n" + "a long text. " * 400}})
    nodes = kinds.get("nodes", kinds); base = {k: v for k, v in nodes.items() if list(v) == ["kind"]}
    for k, v in base.items(): v["takes"] = [{"file": film(pics / f"{k}.mp4", 9, 15) if v["kind"] == "video" else png(pics / f"{k}.png")}]
    put("3", base); import hashlib; put("4", json.loads(json.dumps({k: v for k, v in nodes.items() if k not in base}).replace('"FILM"', '"sha256:' + hashlib.sha256((pics / "Film.mp4").read_bytes()).hexdigest() + '"'))); (W / "edit.json").write_text(json.dumps({"made_new": {"kind": "image", "description": "made in the new one", "takes": [{"file": png(pics / "new.png")}]}})); sys.exit()
a, b = sys.argv[3:5]; A, B = (json.load(open(W / f"{x}.json"))["nodes"] for x in (a, b)); bad = []
def words(v, key=""): # every text a person or a tool has written into a box, by its key
    if isinstance(v, dict): return [w for k, x in v.items() if k not in ("rev", "file", "path", "at_ms", "made_at_ms", "created_at_ms", "basis") for w in words(x, k)]
    if isinstance(v, list): return [w for x in v for w in words(x, key)]
    return [(key, v)] if isinstance(v, str) and v.strip() else []
def takes(v): return [(t.get("number"), Path(t["file"]).name if isinstance(t.get("file"), str) else json.dumps(t.get("file") or t.get("files"), sort_keys=True)) for t in v.get("takes") or []]
def clean(v): return {k: clean(x) if k != "file" else Path(x).name if isinstance(x, str) else x for k, x in v.items() if k != "rev"} if isinstance(v, dict) else [clean(x) for x in v] if isinstance(v, list) else v
len(A) > 100 and len(B) > 100 or bad.append(f"too few boxes to say anything: {len(A)} and {len(B)}")
FA, FB = ({l.split()[1]: l.split()[0] for l in open(W / f"{x}.files")} for x in (a, b)); skip = {"same": set(), "edited": {"pic_1", "words", "pic_4"}, "exactly": set()}[how]
gone = sorted(set(A) - set(B) - ({"pic_4"} if how == "edited" else set())); gone and bad.append(f"boxes gone: {gone[:8]}"); other = {}
for name, box in A.items():
    if name in skip or name not in B: continue
    if takes(box) != takes(B[name]): bad.append(f"{name}: takes {takes(box)[:3]} are now {takes(B[name])[:3]}")
    said = {w for _, w in words(B[name])}; whole = json.dumps(B[name], ensure_ascii=False); lost = [(k, w) for k, w in words(box) if w not in said and json.dumps(w, ensure_ascii=False)[1:-1] not in whole]; text = [x for x in lost if x[0] in ("prompt", "text", "description", "name", "label", "words", "negative_prompt", "lyrics")]
    if text: bad.append(f"{name}: words lost: {str(text[:2])[:300]}")
    if clean(box) != clean(B[name]): other.setdefault(", ".join(sorted(k for k in {*box, *B[name]} if k != "rev" and clean(box.get(k)) != clean(B[name].get(k))))[:120], []).append(name)
lost = sorted(f for f in FA if FB.get(f) != FA[f]); lost and how != "edited" and bad.append(f"files gone or changed: {lost[:5]}")
if how == "exactly" and other: bad.append(f"not the same after a restart: {other}")
if how == "edited":
    B.get("pic_1", {}).get("description") == "changed in the new one" or bad.append("the edit of pic_1 isn't there"); "changed in the new one, für immer" in json.dumps(B.get("words"), ensure_ascii=False) or bad.append("the edit of words isn't there"); len(takes(B.get("made_new", {}))) == 1 or bad.append("the new box or its take isn't there"); "pic_4" in B and bad.append("pic_4 is still there")
da, db = (json.load(open(W / f"{x}.deleted")) for x in (a, b)); set(da) <= set(db) or bad.append(f"Recently deleted had {da}, has {db}")
print(f"         {a} to {b}: {len(A)} and {len(B)} boxes, {sum(len(takes(v)) for v in A.values())} and {sum(len(takes(v)) for v in B.values())} takes, {len(FA)} and {len(FB)} files" + (f"; written differently: {json.dumps(other, ensure_ascii=False)[:700]}" if other and how != "exactly" else ""))
for x in bad[:12]: print("WRONG  ", x)
print("ok      nothing is lost" if not bad else ""); sys.exit(bool(bad))

#!/usr/bin/env python3
"""chats.py <folder> <out>: until it's stopped, keeps every chat of the projects under <folder> in <out>/chats.json, whole, and in <out>/chats.md
to be read: each question with the summary it goes on from, and its answer. A question's pasted text is cut to its two ends there. A project that
is deleted stays in both."""
import json, os, pathlib, signal, sqlite3, sys, time
folder, out = map(pathlib.Path, sys.argv[1:]); kept, texts = {}, {}
signal.signal(signal.SIGTERM, lambda *_: sys.exit())

def look():
    for db in folder.glob("*/project.db"):
        try:
            with sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=2) as c:
                names = {key: json.loads(record).get("name", key) for key, record in c.execute("SELECT key, record FROM lock_assets")}
                versions = c.execute("SELECT key, number, record FROM versions ORDER BY key, number").fetchall()
        except (sqlite3.Error, OSError, ValueError):
            continue
        for key, number, record in versions:
            made = json.loads(record); turn, sha = made.get("turn"), made.get("files", {}).get("text")
            if not turn: continue
            if sha and sha not in texts:
                for at in (db.parent / "files").glob(f"{sha.split(':')[-1]}*"): texts[sha] = at.read_text(errors="replace")
            why = made.get("failure") or {}
            kept.setdefault(db.parent.name, {}).setdefault(names.get(key, key), {})[number] = {
                "number": number, "id": made.get("id"), "after": turn.get("after"), "asked": (turn.get("prompt") or {}).get("text", ""), "answer": texts.get(sha, ""),
                "failure": why.get("message", ""), "room": turn.get("room"), "summed": turn.get("summed"), "ahead": turn.get("ahead"), "unsummed": turn.get("unsummed")}

def short(text):
    words = text.split(" ")
    return text if len(words) < 160 else f"{' '.join(words[:60])}\n\n… *{len(words) - 100:,} words more* …\n\n{' '.join(words[-40:])}"

def told(name, summary):
    quoted = "\n".join(f"> {line}" for line in summary["text"].splitlines()); files = lambda field: ", ".join(f"[file {f['n']}] {f.get('name') or f['kind']}" for f in summary.get(field, [])) or "none"
    asked = summary.get("asked"); word = f"\n>\n> *The person's last message, word for word:* {short((asked.get('text') if isinstance(asked.get('text'), str) else json.dumps(asked)) or '')}" if asked else ""
    return f"**{name}** (files it still sees: {files('files')}; no longer: {files('unseen')})\n\n{quoted}{word}\n"

def lay_out():
    for chats in kept.values():
        for name, versions in chats.items():
            number, before = {made["id"]: made["number"] for made in versions.values()}, {}
            yield f"\n# {name}\n"
            for made in versions.values():
                room = made["room"] or {}; summed = made["summed"]
                yield f"\n## {made['number']}, after {number.get(made['after'], 'nothing')}" + (f" · {json.dumps(room)}" if room else "") + "\n"
                if summed: yield told("Goes on from this summary", summed) if summed["text"] not in before else f"*Goes on from the summary under {before[summed['text']]}.*\n"
                yield f"**Person:** {short(made['asked'])}\n"; yield f"**Model:** {made['answer'] or made['failure'] or '(nothing yet)'}\n"
                if made["answer"] and made["failure"]: yield f"*It failed: {made['failure']}*\n"
                if summed: before.setdefault(summed["text"], made["number"])
                if made["ahead"]: yield told("Summed up after this answer", made["ahead"]); before.setdefault(made["ahead"]["text"], made["number"])
                if made["unsummed"]: yield f"*Not summed up: {json.dumps(made['unsummed'])}*\n"

def put(name, text):
    (out / f"{name}.new").write_text(text); os.replace(out / f"{name}.new", out / name)

out.mkdir(parents=True, exist_ok=True); last = ""
while True:
    look(); now = json.dumps(kept, ensure_ascii=False, indent=1)
    if now != last: put("chats.json", now); put("chats.md", "\n".join(lay_out())); last = now
    time.sleep(1)

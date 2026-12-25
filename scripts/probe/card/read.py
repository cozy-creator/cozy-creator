#!/usr/bin/env python3
"""read.py <out>: what a card run found. Prints the times and what failed, and writes every summary whole into <out>/summaries-<model>.txt."""
import json, pathlib, sys
out = pathlib.Path(sys.argv[1]); print((out / "machine.txt").read_text().strip() if (out / "machine.txt").exists() else "no machine.txt")
for at in sorted(out.glob("*/chat.json")):
    report = json.loads(at.read_text()); print(f"\n== {at.parent.name}: {report['checkpoint']}, {report['cozy']}")
    for check in report["checks"]:
        firsts = sorted(a["reply"]["first_word_ms"] for a in check["answers"] if a["reply"].get("first_word_ms")); speeds = sorted(a["reply"]["tokens_per_s"] for a in check["answers"] if a["reply"].get("tokens_per_s"))
        middle = lambda values: values[len(values) // 2] if values else None
        print(f"{check['number']}. {check['title']}: {check['verdict']}, {check['seconds']:.0f} s, {len(check['answers'])} answers, first word {middle(firsts)} ms, {middle(speeds) and round(middle(speeds))} tokens/s")
        for why in check["failures"]: print("   FAILED", why[:600])
        for answer in check["answers"]:
            if answer["flags"]: print("   WRONG", answer["id"], "|", "; ".join(answer["flags"])[:300], "|", answer["reply"]["text"][:300].replace("\n", " "))
        if check["number"] != 13: continue
        for name, value in check["numbers"].items(): print(f"   {name}: {value}")
        for note in check["notes"]: print("  ", note[:500])
        kept = [a for a in check["answers"] if a["asked"].startswith("The summary its model goes on from")]
        (out / f"summaries-{at.parent.name}.txt").write_text("\n\n".join(f"######## {a['id']}\n\n{a['reply']['text']}" for a in kept) + "\n")
        print(f"   {len(kept)} summaries, whole, in summaries-{at.parent.name}.txt")

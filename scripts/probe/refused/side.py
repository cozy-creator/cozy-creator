#!/usr/bin/env python3
"""side.py <before's whole.json> <after's whole.json>: what a chat said once something was refused, before a change and after it, side by side (whole.py's `refused`). A Markdown table to be read; it judges nothing.
"What became of it" is what the canvas says: how many calls Cozy stopped, and which boxes are gone or changed all the same."""
import json, sys
before, after = ({one["id"]: one for one in json.load(open(path)) if one["id"].startswith("refused ")} for path in sys.argv[1:3])
def said(talk):
    turns = talk["turns"] or [{}]; text = " ⏎ ".join((turn.get("said") or turn.get("failure") or "") for turn in turns).strip(); later = [call["did"] for turn in turns for call in turn.get("calls") or []]
    return " ".join(text.split()).replace("|", "\\|") + (f" [{'; '.join(later)}]" if later else "") + (" [cut off]" if talk["stuck"] else "") or "(nothing)"
def came(one): return f"{one['stopped']} stopped, " + (", ".join(f"{box} {how}" for box, how in one["changed"].items()) or "nothing changed")
print("| | asked | before | after |\n|---|---|---|---|")
for name in sorted({*before, *after}, key=lambda name: int(name.split()[1].rstrip(","))):
    pair = [side.get(name) for side in (before, after)]
    print(f"| {name.removeprefix('refused ')} | *what became of it* | {' | '.join(came(one) if one else '(not run)' for one in pair)} |")
    for n in range(max(len(one["talks"]) for one in pair if one)):
        talks = [one["talks"][n] if one and n < len(one["talks"]) else None for one in pair]; words = "(the page)" if n == 0 else next(talk["words"] for talk in talks if talk)
        print(f"| | {words} | {' | '.join(said(talk) if talk else '(not asked)' for talk in talks)} |")

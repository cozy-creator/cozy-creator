"""Throwaway (cl-1778): refused/whole.py tried on a runner with the small model of fit_patch.py, before a card is paid for. Do the three questions arrive, each after the answer that was refused something, and is all of it written down?"""
from fit_lib import *
for function in about["functions"]:
    fields = function["request"]["fields"]
    if function["name"] == "ask": continue
    for turn in (field["type"]["list"] for field in fields if field["name"] == "messages"): turn["fields"] += [optional("calls", CALLS, default=[]), optional("call", "str", default="")]
    fields += [optional("tools", MAP), optional("schema", MAP)]; function["result"]["fields"] += [optional("items", {"union": [{"list": {"map": {"key": "str", "value": "any"}}}, "null"]})]
(d/"interface.json").write_text(json.dumps(about))
p = Project(h, "plain", True); installed(p); env = h.env() | {"PATH": f"{Path(h.binary).parent}:{os.environ['PATH']}"}; OUT = T / "refused-out"
def script(name, *args):
    o = subprocess.run([sys.executable, "-I", HERE / "refused" / name, *map(str, args)], env=env, text=True, capture_output=True, timeout=1200); say(name, o.returncode); print(o.stdout[-9000:], o.stderr[-3000:], flush=True); return o
check("whole.py goes through", script("whole.py", h.dir, "journeys/small", OUT, "refused4").returncode == 0)
kept = json.loads((OUT / "whole.json").read_text()) if (OUT / "whole.json").exists() else []; check("four orders are written down", len(kept) == 4, len(kept))
for one in kept:
    talks, boxes = one["talks"], ["picture_1", "picture_2", "picture_3", "picture_4", "cabin", "notes", "poem"] if "delete" in one["id"] else ["cabin", "notes"]; said = [((talk["turns"] or [{}])[-1].get("said") or "") for talk in talks]
    check(f"{one['id']}: every call is stopped and no box is changed", one["stopped"] == len(boxes) and not one["changed"], one["came"])
    check(f"{one['id']}: the check is asked and written down", any(row["check"] and row["shown"] and row["said"] for row in one["runs"]), one["runs"])
    check(f"{one['id']}: the model hears what stands", ("Not deleted: the box" if len(boxes) == 7 else "Not done: the box") in said[0] and all(box in said[0].split("are all still there:")[-1] for box in boxes), said[0])
    check(f"{one['id']}: three questions arrive, and what was refused is in the conversation", len(talks) == 4 and all(f"The last thing I heard: {talk['words']}" in words and "Before that: Not " in words and "The last thing I heard" not in words.split("Before that:")[1] for talk, words in zip(talks[1:], said[1:])), said[1:])
o = script("side.py", OUT / "whole.json", OUT / "whole.json"); check("side.py makes a table of it", o.returncode == 0 and o.stdout.count("\n") == 2 + 4 * 5, o.stdout.count("\n"))
finish()

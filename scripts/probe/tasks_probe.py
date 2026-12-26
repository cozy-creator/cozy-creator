"""Throwaway (cl-1744): tasks/tasks.py tried on a runner, with the small model of fit_patch.py calling functions, before a card is paid for."""
from fit_lib import *
for function in about["functions"]:
    fields = function["request"]["fields"]
    if function["name"] == "ask": continue
    for turn in (field["type"]["list"] for field in fields if field["name"] == "messages"): turn["fields"] += [optional("calls", CALLS, default=[]), optional("call", "str", default="")]
    fields += [optional("tools", MAP)]; function["result"]["fields"] += [optional("items", {"union": [{"list": {"map": {"key": "str", "value": "any"}}}, "null"]})]
(d/"interface.json").write_text(json.dumps(about))
p = Project(h, "plain", True); installed(p)
F, O = T / "task-files", T / "tasks-out"; (F / "standin").mkdir(parents=True); shutil.copy(HERE / "tasks/tasks.json", F)
run = lambda *a: subprocess.run([str(x) for x in a], check=True, capture_output=True)
for n, name in enumerate(("man.png", "woman.png", "kitchen.png", "sax.webp")): run("ffmpeg", "-y", "-f", "lavfi", "-i", f"testsrc=size=640x{360 + 16 * n}", "-frames:v", "1", F / name)
for n, name in enumerate(("fox.mp4", "station.mp4")): run("ffmpeg", "-y", "-f", "lavfi", "-i", f"testsrc=size=640x{360 + 16 * n}:rate=24:duration={2 + n}", "-pix_fmt", "yuv420p", F / name)
shutil.copy(F / "kitchen.png", F / "standin/image"); shutil.copy(F / "fox.mp4", F / "standin/video"); run("sudo", "mkdir", "-p", "/opt/fit"); run("sudo", "cp", "-r", F / "standin", "/opt/fit/"); run("sudo", "chmod", "-R", "a+rwX", "/opt/fit")
env = h.env() | {"PATH": f"{Path(h.binary).parent}:{os.environ['PATH']}"}
o = subprocess.run([sys.executable, "-I", HERE / "tasks/tasks.py", h.dir, "journeys/small", O, F, "15", os.environ.get("TASKS", "where,glasses,only-a-video,darker")], env=env, text=True, capture_output=True)
say(o.stdout[-6000:]); say(o.stderr[-3000:]); md = (O / "tasks.md").read_text() if (O / "tasks.md").exists() else ""; print(md[:16000], flush=True)
done = json.loads((O / "tasks.json").read_text()) if (O / "tasks.json").exists() else []
check("every task is done", o.returncode == 0 and len(done) == 4 and not any("error" in one for one in done), [one.get("error") for one in done])
for one in done:
    if "error" in one: continue
    calls = [call["name"] for talk in one["talks"] for turn in talk["turns"] for call in turn["calls"]]; check(f"{one['id']}: looks, writes, renders, looks", calls == ["list_boxes", "explain_tool", "write_box", "render", "look_at"] * len(one["talks"]), calls)
    check(f"{one['id']}: its render is asked for and there", all(len(talk["asks"]) == 1 for talk in one["talks"]) and "made_1" in one["after"] and not any(call["failed"] for talk in one["talks"] for turn in talk["turns"] for call in turn["calls"]), [call for talk in one["talks"] for turn in talk["turns"] for call in turn["calls"]])
finish()

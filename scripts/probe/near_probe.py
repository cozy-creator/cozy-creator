"""Throwaway (cl-1816): near.py tried on a runner, and a small GGUF imported; from refused_probe.py. (cl-1778): refused/whole.py tried on a runner with the small model of fit_patch.py, before a card is paid for. Do the three questions arrive, each after the answer that was refused something, and is all of it written down?"""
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
def step(name, *more):
    o = subprocess.run([sys.executable, "-I", HERE / "near/near.py", name, h.dir, p.dir, T / f"near-{name}", *map(str, more)], env=env, text=True, capture_output=True, timeout=1200); say(name, o.returncode); print(o.stdout[-3000:], o.stderr[-1500:], flush=True); return o
subprocess.run("sudo mkdir -p /opt/fit && sudo chmod 777 /opt/fit", shell=True, check=True)
o = script("whole.py", h.dir, "journeys/small", OUT, "refused1"); check("whole.py goes through", o.returncode == 0)
check("the check's question is taken", step("take").returncode == 0); check("its answers with seeds are read", step("seeds", "-", "8").returncode == 0)
o = step("last", "-"); check("twenty prompts are answered, none written down by this build", "20 prompts, 0 written down" in o.stdout and "errors []" in o.stdout, o.stdout[-600:])
o = h.cozy("model", "install", "hf://unsloth/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf", "q9", "--on", "local", "-y", cwd=p.dir, timeout=900); check("a GGUF is imported from its address", o.code == 0, o)
(T / "q.json").write_text(json.dumps({"messages": [{"role": "user", "text": "Hello"}], "max_tokens": 4})); o = h.cozy("run", "_/qwen3.5/ask", "--on", "local", "--input", T / "q.json", "--model", "model=local/q9", "--json", cwd=p.dir); say("a run with it:", o)
finish()

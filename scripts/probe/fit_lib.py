"""Throwaway (cl-1543): a chat with a small model (fit_patch.py) in a home of its own."""
from lib import *
from playwright.sync_api import sync_playwright
CHROME = dict(channel="chrome", args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
TOOL = "journeys/small/chat"
h = Home("home", os.environ["COZY_MINE"]); say(h.cozy("--version").out.strip()); h.start(); package(h)
d = T / "small"; d.mkdir(exist_ok=True); shutil.copy(T / "pkg/module.wasm", d / "module.wasm")
MESSAGES = '{ name = "messages", type = { list = { name = "Message", fields = [{ name = "role", type = "str" }, { name = "text", type = "str" }, { name = "images", type = { list = { asset = "image" } }, default = [], wire = "optional" }, { name = "thinking", type = "str", default = "", wire = "optional" }] } }, default = [], wire = "optional" }'
TURNS = MESSAGES.replace('{ name = "text", type = "str" }, { name = "images", type = { list = { asset = "image" } }, default = [], wire = "optional" }', '{ name = "text", type = { prompt = ["image"] } }')
HOW = """  { name = "system", type = "str", default = "", wire = "optional" },
  { name = "thinking", type = "bool", default = false, wire = "optional" },
  { name = "max_tokens", type = "int", default = 1024, wire = "optional" },
"""
RESULT = """[functions.result]
fields = [{ name = "text", type = "str" }, { name = "finish_reason", type = "str" }, { name = "capacity_resource", type = "str", default = "", wire = "optional" }, { name = "context", type = { name = "Context", fields = [{ name = "tokens", type = "int" }, { name = "limit", type = "int" }] } }]
"""
function = lambda name, fields: f"""
[[functions]]
name = "{name}"
accelerator = false
tool = {{ label = "Small model" }}
[functions.request]
fields = [
{fields}{HOW}]
{RESULT}"""
(d/"cozy.toml").write_text("""[package]
name = "journeys/small"
version = "0.1.0"
summary = "A small model"
""" + "".join(function(name, f'  {{ name = "prompt", type = {{ prompt = ["image"] }}, wire = "required" }},\n  {TURNS},\n') for name in ("chat", "write")) + function("ask", f"  {MESSAGES},\n"))
o = h.cozy("package", "build", d, "--json"); check("the small model's package builds", o.code == 0, o)
about = json.loads((d/"manifest.json").read_text())
# What the real one takes more: turns that call functions, functions, a schema, and how it's sampled.
def optional(name, type, **more): return {"name": name, "type": type, "wire": "optional", "default": None, **more}
CALLS = {"list": {"fields": [{"name": name, "type": "str"} for name in ("id", "name", "arguments")]}}
MAP = {"union": [{"map": {"key": "str", "value": "any"}}, "null"]}
for function in about["functions"]:
    if function["name"] != "ask": continue
    fields = function["request"]["fields"]
    for turn in (field["type"]["list"] for field in fields if field["name"] == "messages"):
        turn["fields"] += [optional("calls", CALLS, default=[]), optional("call", "str", default="")]
        for part in turn["fields"]:
            if part["name"] == "text": part.update(default="", wire="optional")
    fields += [optional("prompt", "str", default=""), optional("temperature", {"union": ["float", "null"]}), optional("presence_penalty", {"union": ["float", "null"]}), optional("seed", {"union": ["int", "null"]}), optional("draft_policy", {"union": ["str", "null"]}), optional("schema", MAP), optional("tools", MAP)]
(d/"interface.json").write_text(json.dumps(about)); say("its interface is written")

def installed(p):
    ask = {"package": "journeys/small", "version": "0.1.0", "path": str(d / "module.wasm"), "interface_path": str(d / "interface.json")}
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome"); page = b.new_page(); page.goto(p.cozy("open", "--json").json()["url"])
        o = page.evaluate("async (ask) => { const r = await fetch('/v1/packages/install', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(ask) }); return [r.status, await r.text()] }", ask); b.close()
    check("it installs", o[0] < 300, o)

def chatted(p):
    o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input=f'chat:\n  kind: text\n  {TOOL}:\n    prompt: ""\n', text=True, capture_output=True); check(f"{p.dir.name}: its chat box", o.returncode == 0, o)

LOG = ("Fair wind from the north west since noon, all plain sail set and the sea moderate. At two bells we raised a brig to leeward, standing south, who showed no colours. "
       "The carpenter reports nine inches in the well and has sounded it twice. Served out water, three pints to a man. Bread good, cheese poor. Latitude by observation forty-one degrees and ten minutes. ")
def page_of_log(n): return f"Here is page {n} of the log. What happens on it? " + (LOG * 5).strip()
FACTS = ("our boat is called Marigold", "she is moored at berth 14")
FIRST = f"Hello! I'm planning a week at sea with my daughter. Remember: {FACTS[0]}. Remember: {FACTS[1]}. What should we check before we leave?"
ASK = "What did I ask you to remember?"
SHOTS = T / "damaged"; SHOTS.mkdir(exist_ok=True)

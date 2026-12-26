"""Throwaway (cl-1744): a new chat box in a real browser, with nothing turned on: it looks, makes a box, asks before it renders, says what it did, and Undo takes that back. The small model of fit_patch.py calls the functions; a render is a file (claude/cl-1744-tasks)."""
from fit_page import *
for function in about["functions"]:
    fields = function["request"]["fields"]
    if function["name"] == "ask": continue
    for turn in (field["type"]["list"] for field in fields if field["name"] == "messages"): turn["fields"] += [optional("calls", CALLS, default=[]), optional("call", "str", default="")]
    fields += [optional("tools", MAP)]; function["result"]["fields"] += [optional("items", {"union": [{"list": {"map": {"key": "str", "value": "any"}}}, "null"]})]
(d/"interface.json").write_text(json.dumps(about))
subprocess.run("(sudo apt-get update && sudo apt-get install -y ffmpeg) > /dev/null 2>&1; sudo mkdir -p /opt/fit/standin && sudo chmod -R a+rwX /opt/fit", shell=True)
subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=size=640x360", "-frames:v", "1", "-f", "image2", "-c:v", "png", "/opt/fit/standin/image"], check=True, capture_output=True)
for plain in (True, False):
    p = Project(h, "plain" if plain else "encrypted", plain); installed(p); chatted(p); o = p.cozy("machine", "use", "local"); check(f"{p.dir.name}: it renders here", o.code == 0, o)
    with sync_playwright() as pw:
        s = Page(pw, p); name = p.dir.name; at = lambda what: s.chat.get_by_role("group", name="It asks you")
        s.click("Settings"); s.page.wait_for_timeout(400); s.shot("settings"); check(f"{name}: Settings has no switch for it", s.chat.get_by_role("switch", name="Let it work on this project").count() == 0 and s.chat.locator(".chat-settings").count() == 1); s.click("Settings")
        s.ask("Where are you? Please make me a picture of a fox."); s.till("it asks before it renders", lambda: at(0).count() == 1); s.shot("asks"); check(f"{name}: it says what", "It wants to render made_1" in at(0).inner_text(), at(0).inner_text())
        check(f"{name}: with its box made and nothing rendered yet", "made_1" in p.cozy("get", "--all").out and "number: 1" not in p.cozy("get", "made_1").out, p.cozy("get", "made_1"))
        s.press(at(0).get_by_role("button", name="Render")); s.till("it goes on to its answer", lambda: s.sends() and "I was told" in s.last()[0]); s.shot("done"); said = s.chat.inner_text()
        check(f"{name}: what it did is said, in words", all(one in said for one in ("Listed the boxes", "Made made_1", "Rendered made_1", "Looked at made_1")) and "write_box" not in said, said[-1500:])
        check(f"{name}: it was told where it is", "You are a chat on the canvas of Cozy Creator" in s.last()[0], s.last()[0])
        s.open(); s.till("a reload keeps it", lambda: "Rendered made_1" in s.chat.inner_text()); s.shot("reloaded")
        check(f"{name}: no error in the console, no broken page, no 5xx", not s.bad, s.bad); s.b.close()
    told = p.cozy("get", "chat").out; check(f"{name}: its box lists none of Cozy's functions", "write_box" not in told and "list_boxes" not in told, told)
finish()

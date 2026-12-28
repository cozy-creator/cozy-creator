"""cl-1762: what `cozy run` says it downloads, asked cold and warm."""
from floor_page import *
s = Page(300, boat=FLUX)
def ask(*more): o = s.p.cozy("run", "flux.3-klein/image", "prompt=a wooden boat", *more); say(more, re.findall(r"This downloads.*?\)\)?\.", said(o)))
ask("--no-enhance"); ask("--no-enhance"); time.sleep(5); ask("--no-enhance"); ask("--no-enhance", "aspect_ratio=1:1"); s.box("boat"); s.render()
s.page.get_by_role("group", name="Before it downloads").first.wait_for(timeout=60000); say("page", s.says()); ask("--no-enhance"); ask()
s.end()

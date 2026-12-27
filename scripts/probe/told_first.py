"""cl-1762, task 2: three drafts of how a render says that it downloads first, put into the real page. Pictures for Paul; nothing of it is built."""
from floor_page import *
s = Page(300, boat=FLUX); p = s.page; s.box("boat"); p.wait_for_timeout(2500); s.shot("told-0-now")
say("render-at:", p.locator(".render-at").first.evaluate("e => e.outerHTML")[:1500]); say("under:", p.locator(".here-under").evaluate_all("es => es.map(e => e.outerHTML.slice(0, 600))"))
clear = "document.querySelectorAll('[data-draft]').forEach(e => e.remove()); const b = document.querySelector('.render-at .run'); if (window.__was) b.innerHTML = window.__was; window.__was = b.innerHTML;"
notes = "const at = document.querySelector('.render-at'); const n = document.createElement('span'); n.className = 'render-notes'; n.dataset.draft = 1; n.innerHTML = %s; at.prepend(n);"
A = clear + notes % json.dumps('<span class="render-time">Downloads 19 GB first</span>')
B = clear + "b.lastChild.textContent = 'Download 19 GB and render';" + notes % json.dumps('<span class="render-time">FLUX.3 Klein · 281 GB stay free</span>')
C = clear + """const u = document.querySelector('.here-under .here-all') || (() => { const o = document.createElement('div'); o.className = 'here-under canvas-control'; o.dataset.draft = 1; o.innerHTML = '<div class="here-all"></div>'; document.querySelector('.focus-card').append(o); return o.firstChild })();
const d = document.createElement('div'); d.className = 'status slow-notice canvas-control'; d.dataset.draft = 1; d.innerHTML = '<p>FLUX.3 Klein isn\\u2019t on this computer yet. It takes 19 GB once, and 281 GB stay free.</p><p><button type="button" class="run">Download and render</button> <button type="button" class="tb">Render on a new rental</button></p>'; u.prepend(d);"""
for name, js in (("told-a-a-line-beside-render", A), ("told-b-the-button-says-it", B), ("told-c-asked-once", C)):
    p.evaluate("() => {" + js + "}"); p.wait_for_timeout(500); s.shot(name)
s.end()

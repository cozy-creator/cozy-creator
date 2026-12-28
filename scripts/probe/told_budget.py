"""cl-1762: a draft of how Cozy says its budget, put into the real page. Nothing of it is built."""
from floor_page import *
s = Page(300, boat=FLUX); p = s.page; s.box("boat"); p.wait_for_timeout(2500)
def note(words):
    p.evaluate("""words => { document.querySelectorAll('[data-draft]').forEach(e => e.remove());
      const u = document.querySelector('.here-under .here-all') || (() => { const o = document.createElement('div'); o.className = 'here-under canvas-control'; o.dataset.draft = 1; o.innerHTML = '<div class="here-all"></div>'; document.querySelector('.focus-card').append(o); return o.firstChild })();
      const d = document.createElement('div'); d.className = 'status no-room canvas-control'; d.dataset.draft = 1; d.innerHTML = '<div>' + words + '</div>'; u.prepend(d); }""", words)
    p.wait_for_timeout(500)
gb = lambda n: f'<input value="{n}" inputmode="numeric" style="width:4.5em;text-align:right" aria-label="GB"> GB'
both = lambda go: f'<p><button type="button" class="run">{go}</button> <button type="button" class="act">Render on a new rental</button></p>'
note(f'<p>Cozy keeps its models on this computer, up to {gb(100)}.</p><p class="muted">300 GB is free, and 50 GB of that always stays free. This render downloads 19 GB first (FLUX.3 Klein).</p>' + both("OK, render")); s.shot("budget-1-told-once")
note(f'<p>Cozy keeps its models on this computer, up to {gb(60)}.</p><p class="muted">Running well on your own computer takes about 100 GB. With less, Cozy asks before each download. This render downloads 19 GB first (FLUX.3 Klein).</p>' + both("OK, render")); s.shot("budget-2-set-to-less")
note('<p>This render downloads 19 GB first (FLUX.3 Klein).</p><p class="muted">Cozy’s models then take 45 GB of the 60 GB they may use here.</p>' + both("Download 19 GB and render")); s.shot("budget-3-a-small-budget-asks")
note(f'<p>This render needs 43 GB of models, 28 GB more than fit in the 60 GB they may use here.</p><p>Let them use up to {gb(90)}.</p><p class="muted">Cozy’s models take 45 GB now. 240 GB is free.</p>' + both("OK, render")); s.shot("budget-4-not-enough")
s.end()

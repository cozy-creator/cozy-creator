"""cl-1762 with cl-1006: how much models may take, in Settings: typed, saved, changed, reloaded; and what rewrites prompts stays as it was, and the other way round."""
from floor_page import *
s = Page(300, boat=FLUX); p, h = s.page, s.h; budget = lambda: h.cozy("config", "get", "machine.models_budget").out.strip()
def opened():
    p.goto(s.base); p.wait_for_timeout(1500); p.locator(".main-menu-trigger").first.click(timeout=15000); p.get_by_role("menuitem", name="Settings", exact=True).first.click(timeout=15000); p.get_by_text("Models on this computer").first.scroll_into_view_if_needed(timeout=15000); p.wait_for_timeout(700)
field = lambda: p.get_by_label("GB for Cozy's models").first; save = lambda: p.get_by_role("button", name="Save", exact=True).first; mode = lambda name: p.get_by_role("radio", name=name).first
opened(); text = p.inner_text("body"); check("nothing is set, and it says so", field().input_value() == "" and "Not set yet" in text, text[-500:]); check("nothing to save", save().is_disabled()); s.shot("settings-1-unset")
field().fill("150"); save().click(); p.wait_for_timeout(1500); say("config:", budget()); check("150 is kept", "150000000000" in budget() or "150" in budget(), budget()); check("and nothing left to save", save().is_disabled() and field().input_value() == "150", field().input_value())
mode("Off").click(); p.wait_for_timeout(1500); check("the rewriter's setting leaves it alone", "150" in budget() and field().input_value() == "150", budget())
opened(); check("after a reload it's there", field().input_value() == "150" and mode("Off").get_attribute("aria-checked") == "true", field().input_value()); s.shot("settings-2-150")
field().fill("60"); p.wait_for_timeout(300); check("below 100 it says what follows", "Cozy asks before each download" in p.inner_text("body")); field().press("Enter"); p.wait_for_timeout(1500); check("Enter saves", "60000000000" in budget() or "60" in budget(), budget()); check("and leaves the rewriter alone", "off" in h.cozy("config", "get", "calcifer.prompt_enhancer").out, h.cozy("config", "get", "calcifer.prompt_enhancer").out); s.shot("settings-3-60")
h.cozy("config", "set", "machine.models_budget", "120GB"); opened(); check("what a terminal set is there after a reload", field().input_value() == "120", field().input_value()); s.shot("settings-4-120")
s.end()

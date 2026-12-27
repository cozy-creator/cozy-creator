"""cl-1799: a render without room gets a new rental that never comes. What does its box say, and is another try one press? The Hub is a stand-in for rentals; all else it passes on to the real one."""
import hashlib, http.server, secrets, threading, urllib.error, urllib.request
from datetime import datetime, timezone
from floor_page import *
REAL, ORDERS, FAILS = "https://tensorhub.com", {}, 25
SKU = {"name": "rtx-a4000", "accelerator_model": "rtx-a4000", "base_worker_profile": "cuda", "compute_capability": "8.6", "cpu_arch": "x86_64", "vram_gb": 16,
       "widths": [{"accelerator_count": 1, "price_usd_micros_per_hour": 250000, "container_disk_gb": 120, "vcpu_count": 8, "memory_gb": 32, "expected_price": {"hours": 1.0, "download_gb": 20, "gpu_usd_micros": 250000, "disk_usd_micros": 0, "download_usd_micros": 0, "total_usd_micros": 250000}}]}
def rental(r):
    if time.time() - r["at"] > FAILS: r["says"].update(state="failed", ended_at=datetime.now(timezone.utc).isoformat(), detail="no rtx-a4000 x1 is on sale from any provider", failure={"code": "no_capacity"})
    return r["says"]
class Hub(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(s, *a): pass
    def answer(s, code, body, kind="application/json"):
        body = body if isinstance(body, bytes) else json.dumps(body).encode(); s.send_response(code); s.send_header("content-type", kind); s.send_header("content-length", str(len(body))); s.end_headers(); s.command != "HEAD" and s.wfile.write(body)
    def any(s):
        path, at, body = s.path.split("?")[0], f"http://{s.headers['host']}", s.rfile.read(int(s.headers.get("content-length") or 0))
        if path == "/v1/rental-skus": return s.answer(200, [SKU])
        if path.startswith("/v1/rental-skus/"): return s.answer(200, {"known": path.endswith("a4000"), "offered": path.endswith("a4000"), "sku": SKU})
        if path == "/v1/rental-quotes": return s.answer(200, {"price_usd_micros_per_hour": 250000, "container_disk_gb": 120, "expected_price": SKU["widths"][0]["expected_price"]})
        if path == "/v1/rentals" and s.command == "POST":
            ask, key = json.loads(body), s.headers.get("idempotency-key"); say("ordered:", ask.get("sku"), ask.get("max_usd_micros_per_hour"))
            if key not in ORDERS: ORDERS[key] = {"at": time.time(), "says": {"rental_id": f"0000000{len(ORDERS)}-0000-4000-8000-{secrets.token_hex(6)}", "name": ask["name"], "state": "pending_acquisition", "sku": ask["sku"], "requested_accelerator_model": ask["sku"], "accelerator_count": 1, "hourly_rate_usd_micros": 250000, "spend_usd_micros": 0, "container_disk_gb": 120, "created_at": datetime.now(timezone.utc).isoformat()}}
            return s.answer(201, rental(ORDERS[key]))
        if path == "/v1/rentals": return s.answer(200, {"rentals": [rental(r) for r in ORDERS.values()]})
        if path.startswith("/v1/rentals/"):
            found = [r for r in ORDERS.values() if r["says"]["rental_id"] == path.split("/")[3]]
            return s.answer(200, rental(found[0])) if found else s.answer(404, {"error": {"kind": "not_found", "code": "rental.not_found", "message": "no such rental"}})
        if path == "/v1/accounts/current": return s.answer(200, {"name": "a", "user_id": "u", "orgs": []})
        if path == "/v1/execution-environment": return s.answer(200, {"environment": {"TENSORHUB_ORIGIN": at, "TENSORHUB_PUBLIC_ORIGIN": at}})
        if path == "/.well-known/oauth-protected-resource": return s.answer(200, {"resource": at, "authorization_servers": [], "authorization_details_types_supported": []})
        keep = {k: v for k, v in s.headers.items() if k.lower() in ("accept", "content-type", "range", "user-agent")}
        try:
            with urllib.request.urlopen(urllib.request.Request(REAL + s.path, data=body or None, headers=keep, method=s.command), timeout=60) as o: code, out, kind = o.status, o.read(), o.headers.get("content-type", "")
        except urllib.error.HTTPError as e: code, out, kind = e.code, e.read(), e.headers.get("content-type", "")
        code >= 400 and say("the real Hub:", s.command, path, code, out[:160]); s.answer(code, out, kind)
    do_GET = do_POST = do_PUT = do_DELETE = do_HEAD = do_PATCH = any
server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub); threading.Thread(target=server.serve_forever, daemon=True).start(); AT = f"http://127.0.0.1:{server.server_port}"
b64, starts = lambda b: base64.urlsafe_b64encode(b).decode().rstrip("="), Home.start
def start(h, *a, **k):
    """As `cozy login` leaves it, at the stand-in."""
    say("hub:", said(h.cozy("config", "set", "hub_url", AT))); keys = next(p for p in (h.dir / ".cozy" / "keys", h.dir / "keys") if p.parent.exists()); keys.mkdir(parents=True, exist_ok=True); name = hashlib.sha256(AT.encode()).hexdigest()
    der = bytes.fromhex("3034020100300b0609608648016503040312042280 20".replace(" ", "")) + secrets.token_bytes(32)
    for file, doc in ((f"device-{name}.json", {"version": 2, "algorithm": "ml-dsa-65", "hub": AT, "email": "a@example.test", "device_key_id": "dk_test", "private_key": b64(der)}), (f"device-{name}.bearer.json", {"token": "test", "expires": 4294967295, "device_key_id": "dk_test"})): (keys / file).write_text(json.dumps(doc)); (keys / file).chmod(0o600)
    return starts(h, *a, **k)
Home.start = start
s = Page(54, boat={**FLUX, "rewriter": os.environ.get("REWRITER", "off")}); p = s.page; say("signed in:", said(s.h.cozy("login", "--status"))[:200]); s.box("boat"); s.render(); wait = lambda what, is_, secs=120: next((True for _ in range(secs * 4) if is_() or p.wait_for_timeout(250)), None) or check(what, False, (s.says(), s.runs(), p.locator(".focus-viewport").first.inner_text()[:300]))
wait("it waits for room", s.says); say("before:", s.says()); s.shot("never-1-waits")
p.locator(".no-room").get_by_role("button", name="Render on a new rental").click(); p.get_by_label("New rental", exact=True).select_option("new:rtx-a4000"); press = p.locator(".no-room").get_by_role("button", name=re.compile("Render on a new RTX A4000")); press.wait_for(timeout=60000); s.shot("never-2-price"); press.click(); t = time.time()
wait("its order goes", lambda: ORDERS); p.wait_for_timeout(2500); notes = [n.replace("\n", " | ") for n in p.locator(".note-stack").all_inner_texts()]; say("said:", notes); s.shot("never-3-ordered")
check("what it says names the card, not the order", any("the new RTX A4000" in n and "rent-" not in n for n in notes), notes); say("on its way:", p.locator(".focus-viewport").first.inner_text()[:200].replace("\n", " | "), s.runs())
wait("it says that the rental never came", lambda: "come up" in s.says()); say(f"{time.time() - t:.0f} s after the order:", s.says()); again = p.locator(".no-room").get_by_role("button", name=re.compile("Render on a new RTX A4000"))
check("one way to write the card", "rtx" not in p.locator(".no-room").first.inner_text() and "1×" not in p.locator(".no-room").first.inner_text(), s.says())
try: again.wait_for(timeout=30000); check("another try is one press, with its price", again.is_enabled(), again.inner_text())
except Exception as e: check("another try is one press, with its price", False, str(e)[:200])
p.wait_for_timeout(6000); s.shot("never-4-never-came"); say("runs:", s.runs()); check("no take failed", "Failed" not in p.locator(".focus-viewport").first.inner_text())
again.click(); wait("the second try is ordered", lambda: len(ORDERS) == 2); p.wait_for_timeout(2500); s.shot("never-5-again"); check("it goes to the second one", len(ORDERS) == 2 and "didn't come up" not in s.says(), s.says()); s.vol.leave(120)
wait("with room it renders here", lambda: ran(s.runs()) or s.coming()); say("with room:", s.coming(), s.runs()); s.end()

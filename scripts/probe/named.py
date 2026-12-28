"""cl-1799: a new rental gets its name and starts: what does its box say on the way? The Hub is a stand-in for rentals; all else it passes on to the real one."""
import hashlib, http.server, secrets, threading, urllib.error, urllib.request
from datetime import datetime, timezone
from floor_page import *
REAL, ORDERS, FAILS = "https://tensorhub.com", {}, 25
SKU = {"name": "rtx-a4000", "accelerator_model": "NVIDIA RTX A4000", "base_worker_profile": "cuda", "compute_capability": "8.6", "cpu_arch": "x86_64", "vram_gb": 16,
       "widths": [{"accelerator_count": 1, "price_usd_micros_per_hour": 250000, "container_disk_gb": 120, "vcpu_count": 8, "memory_gb": 32, "expected_price": {"hours": 1.0, "download_gb": 20, "gpu_usd_micros": 250000, "disk_usd_micros": 0, "download_usd_micros": 0, "total_usd_micros": 250000}}]}
# From the order on, as the Hub said a real one on 28 December: when, its state, its name, and the phase of its boot.
COURSE = [(0, "pending_acquisition", None, None), (7, "acquiring", None, "create"), (14, "booting", "sullivan", "container"), (21, "booting", "sullivan", "host"), (28, "booting", "sullivan", "runtime")]
now = lambda: datetime.now(timezone.utc).isoformat()
def rental(r):
    at, state, name, phase = [c for c in COURSE if time.time() - r["at"] >= c[0]][-1]
    if time.time() - r["at"] > 36: r["says"].update(state="failed", ended_at=now(), detail="no rtx-a4000 x1 is on sale from any provider", failure={"code": "no_capacity"}, boot=None)
    else: r["says"].update(state=state, machine_name=name, boot=phase and {"attempt": 1, "state": "obligated" if phase == "create" else "booting", "phase": phase, "started_at": r["says"]["created_at"], "observed_at": now(), "last_progress_at": now()})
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
wait("its order goes", lambda: ORDERS); said_, t0, shown = [], time.time(), set()
while time.time() - t0 < 35:
    words = " | ".join(w for w in p.locator(".focus-viewport").first.inner_text().split("\n") if w.strip()); head = re.sub(r"· \d+s?( \|)?", "|", words.split("| Cancel")[0].split("| harbour |")[-1])[:160]
    if not said_ or said_[-1] != head:
        said_.append(head); say(f"{time.time() - t0:.0f} s:", head)
        stage = next((n for n in ("sullivan", "Renting") if n in head), "other")
        if len(shown) < 8: shown.add(head); s.shot(f"named-{len(shown)}")
    p.wait_for_timeout(300)
machine = next((m for m in (s.h.cozy("machine", "ls", "--json").json() or {}).get("machines", []) if m.get("kind") == "rental"), {}); say("machine ls:", {k: machine.get(k) for k in ("name", "placeholder", "state", "boot")})
check("the sentence it began with stays", all("Renting an RTX A4000" in w for w in said_ if "sullivan" in w) and any("sullivan" in w for w in said_), said_)
check("no inner words", not [w for w in said_ if re.search(r"container|: host|runtime|acquisition|NVIDIA", w, re.I)], said_)
wait("then it says that it never came", lambda: "come up" in s.says()); say(s.says()); s.shot("named-9-never-came"); s.end()

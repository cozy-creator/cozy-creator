"""cl-1762: an upload of 4.8 GB with 12 GB free, no engine running. Does it cost a model, and is all of it there at the end? The Hub is an address where nobody answers, so nothing leaves this machine."""
import base64, hashlib, secrets
from floor_lib import *
OLD, AT = "cyberdelia/cyberrealistic-xl", "http://127.0.0.1:9"
def signed_in(h):
    """As `cozy login` leaves it, at that address."""
    keys = h.dir / ".cozy" / "keys"; keys.mkdir(parents=True, exist_ok=True); name = hashlib.sha256(AT.encode()).hexdigest(); b64 = lambda b: base64.urlsafe_b64encode(b).decode().rstrip("=")
    der = bytes.fromhex("3034020100300b060960864801650304031204228020") + secrets.token_bytes(32)
    for file, doc in ((f"device-{name}.json", {"version": 2, "algorithm": "ml-dsa-65", "hub": AT, "email": "a@example.test", "device_key_id": "dk_test", "private_key": b64(der)}), (f"device-{name}.bearer.json", {"token": "test", "expires": 4294967295, "device_key_id": "dk_test"})): (keys / file).write_text(json.dumps(doc)); (keys / file).chmod(0o600)
data = T / "data"; data.mkdir()
for n in range(6): f = data / f"clip{n}.bin"; f.write_bytes(bytes([n + 1]) * 64); os.truncate(f, 800_000_000)
for side in [side for side in ("rc", "mine") if Path(os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]).exists()]:
    h = Home(f"home-{side}", os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]); vol = Vol(T / f"disk-{side}", 500); store = vol.at / "store"; h.cozy("config", "set", "machine.store", store); vol.leave(120); h.start()
    o = h.cozy("model", "install", OLD, "--on", "local", "--json"); check(f"{side}: {OLD} is here", o.code == 0, o); at = time.time() - 40 * 86400
    for f in (store / "uses").iterdir(): f.is_file() and not f.name.startswith(".") and os.utime(f, (at, at))
    big = lambda: sorted(p.stat().st_size for p in (store / "blobs").rglob("*") if p.is_file() and p.stat().st_size > 5e7); weights = [n for n in big() if n != 800_000_000]
    h.kill(); h.cozy("config", "set", "hub_url", AT); signed_in(h); h.start(); vol.leave(12); o = h.cozy("dataset", "push", data, "a/trial", "--json", timeout=600); said = ((o.json() or {}).get("error") or {})
    now = big(); up = now.count(800_000_000); left = [n for n in now if n != 800_000_000]; say(f"{side}: the push says {said.get('code')}: {said.get('message', '')[:160]} | uploaded and there: {up} of 6 | the model's bytes there: {sum(left) / 1e9:.1f} of {sum(weights) / 1e9:.1f} GB | {vol.free():.1f} GB free")
    if side == "mine": check("the whole upload is there", up == 6 and said.get("code") != "dataset_blob_missing", o); check("no model went for it", left == weights, (left, weights))
    else: say("on the RC", "a model went for it" if left != weights else "nothing went")
    h.kill(); subprocess.run(["sudo", "umount", "-l", str(vol.at)]); vol.image.unlink()
finish()

"""cl-1762: `cozy model install` on a person's own computer with little space; and what has to go on below the floor all the same."""
from floor_lib import *
SMALL, MODEL, LANE, GB = "hzwer/practical-rife", "black-forest-labs/flux-3-klein", "nvfp4", 7.6
for side in ("mine", "rc"):
    h = Home(f"home-{side}", os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]); vol = Vol(T / f"disk-{side}", 300); o = h.cozy("config", "set", "machine.store", vol.at / "store"); check(f"{side}: the store is on the disk", o.code == 0, o); h.start()
    def install(m, *more): t = time.time(); b = vol.free(); o = h.cozy("model", "install", m, "--on", "local", "--json", *more, timeout=900); say(f"{side}: {m}: exit {o.code} in {time.time() - t:.0f} s, {b:.1f} GB free before, {vol.free():.1f} after"); return o
    o = install(SMALL); check(f"{side}: a small model comes, 300 GB free", o.code == 0, o); vol.leave(53); before = vol.free(); o = install(MODEL, "--lane", LANE); say("  it says:", said(o)); after = vol.free()
    if side == "rc": say(f"rc: with 53 GB free it takes {before - after:.1f} GB, {after:.1f} are left"); h.kill(); continue
    check("mine: with 53 GB free a model of 7.6 GB doesn't come", o.code != 0 and before - after < 0.1, (o.code, before - after)); check("mine: what it says has what is free and what stays free", "50 GB" in said(o) and "53 GB" in said(o), said(o)); say("  held:", {k: v["total_bytes"] for k, v in held(h).items()})
    vol.leave(62); o = install(MODEL, "--lane", LANE); check("mine: with 62 GB free it comes", o.code == 0 and vol.free() > 50, (vol.free(), o)); say("  held:", {k: (v["total_bytes"], v.get("used_ms")) for k, v in held(h).items()})
    vol.leave(40); say("mine: 40 GB free, below the floor"); o = install("cyberdelia/cyberrealistic-xl"); check("mine: no model comes", o.code != 0 and "disk_full" in o.out + o.err, o); say("  it says:", said(o)); check("mine: no other model went for it", list(held(h)) == [MODEL], held(h))
    p = Project(h, "work", True); shutil.copytree(HERE, T / "src", dirs_exist_ok=True); d = T / "pkg"; d.mkdir(); shutil.copy(HERE / "big.wasm", d / "module.wasm")
    (d / "cozy.toml").write_text('[package]\nname = "journeys/big"\nversion = "0.1.0"\nsummary = "Answers with seven files of 32 MB"\n\n[[functions]]\nname = "big"\naccelerator = false\n[functions.request]\nfields = [{ name = "input", type = "str", wire = "required" }]\n[functions.result]\nfields = [{ name = "files", type = "str" }]\n')
    o = h.cozy("package", "build", d, "--json"); check("mine: a package is built", o.code == 0, o); o = p.cozy("run", d / "module.wasm" / "big", "input=1", "--json"); say("  a run that makes 224 MB:", o.code, said(o)[-300:]); vol.leave(40)
    o = h.cozy("doctor"); say("  doctor:", [l for l in (o.out + o.err).splitlines() if "disk" in l]); disk = (h.cozy("machine", "show", "local", "--json").json() or {}).get("status", {}); say("  the machine says:", {k: v for k, v in disk.items() if k.startswith("disk")})
    hold = json.loads((h.dir / ".cozy/run/calcifer.lock.holder").read_text()); import urllib.request
    r = urllib.request.Request(f"http://{hold['address']}/v1/sidecars/provision", b"{}", {"Content-Type": "application/json", "Authorization": "Bearer " + hold.get("token", "")})
    try: a = urllib.request.urlopen(r, timeout=600).read()[:300]
    except Exception as e: a = f"{e} {getattr(e, 'read', lambda: b'')()[:300]}"
    libs = [str(f.relative_to(h.dir)) for f in (h.dir / ".cozy").rglob("libstrassen_kernels_*")]; say("  its kernel library:", a, libs, f"{vol.free():.1f} GB free"); h.kill()
finish()

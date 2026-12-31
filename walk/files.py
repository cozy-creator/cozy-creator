"""files.py small|large [walk]: aria2c's list for the weights, from the nodes' own list with its checksums. walk: only the headers of the large ones, stretched to their size with nothing."""
import importlib.util, json, pathlib, re, struct, sys, urllib.request
R = pathlib.Path(__file__).parent; M = R / "comfy/models"; src = (R / "comfy/custom_nodes/ComfyUI-MAGI2-Mamad/engine/download.py").read_text()
from typing import NamedTuple
names = {"NamedTuple": NamedTuple, "partial": type("P", (), {"EARLIER": None})}; exec(src[src.index("HUB ="):src.index("UPSCALER = {")], names); F, X = names["FILES"], names["REFINER"]
want = dict(small=[F["text"], F["vae"], F["sound"], X["refiner_int8"], X["refiner_lora"]], large=[F["ours"]])[sys.argv[1]]
where = lambda f: M / f.kind / f.sub / f.name; url = lambda f: f"{names['HUB']}/{f.source[0]}/resolve/{f.source[1]}/{f.path}"
if sys.argv[2:] != ["walk"]:
    print("\n".join(f"{url(f)}\n  dir={where(f).parent}\n  out={f.name}\n  checksum=sha-256={f.sha}" for f in want))
else:
    for f in want:
        p = where(f); p.parent.mkdir(parents=True, exist_ok=True)
        if f.size < 2e9:
            urllib.request.urlretrieve(url(f), p); print(f.name, p.stat().st_size == f.size); continue
        get = lambda a, b: urllib.request.urlopen(urllib.request.Request(url(f), headers={"Range": f"bytes={a}-{b}"})).read()
        n = struct.unpack("<Q", get(0, 7))[0]
        with open(p, "wb") as o:
            o.write(get(0, 7 + n)); o.truncate(f.size)
        print(f.name, "header", n, "of", f.size)

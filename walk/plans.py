"""What the nodes themselves plan for these films on an RTX 5090: whole or in pieces, and how long."""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent / "comfy")); sys.argv = ["x", "--cpu"]
import comfy.options; comfy.options.enable_args_parsing()
sys.path.insert(0, str(pathlib.Path(__file__).parent / "comfy/custom_nodes/ComfyUI-MAGI2-Mamad"))
from engine import estimate as E
for name, seconds, bits, attention in (("dense", 30, "4*16", None), ("sparse", 30, "4*16", dict(method="sol", tau=.9, first_step=7)), ("sparse 1.0", 30, "4*16", dict(method="sol", tau=1., first_step=7)), ("probe", 5, "4*1+1.58*6+4*1+1.58*7+4*1", dict(method="kitchen (8-bit)", first_step=1)), ("dense, 1.58 bits", 30, "auto", None)):
    for ssd in (3, 5, 8):
        try:
            clip = dict(width=896, height=512, seconds=seconds, steps=16, bits=bits); clip.update(dict(attention=attention) if attention else {})
            a = E.estimate({"clip": clip, "pc": dict(card="RTX 5090", card_free_gb=31.3, ram_free_gb=56, ssd_gb_s=ssd)})
            print("PLAN", name, f"SSD {ssd} GB/s:", "fits" if a["fits"] else "DOESN'T FIT", f"{a['total_s']:.0f} s, pace {a['pace']},", {p["key"]: round(p["s"]) for p in a["parts"]}, json.dumps(a["plan"])[:500])
        except Exception as e:
            print("PLAN", name, ssd, type(e).__name__, str(e)[:300])

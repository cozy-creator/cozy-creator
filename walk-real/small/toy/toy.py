"""A small model of the official Preview architecture with random weights, one guided step.

toy.py OUT_DIR [--layers N] [--mode bf16|f32]  writes config.json, model.safetensors (official names), inputs and the official result.
"""
import argparse, json, pathlib
import original  # noqa: F401
import torch
from safetensors.torch import save_file
from inference.common.magi2_config import Magi2Config
from inference.model.magi2_preview import Transformer
from inference.pipeline.preview_data_proxy import Magi2DataProxy
from inference.pipeline.sampler import Magi2PreviewSampler

p = argparse.ArgumentParser()
p.add_argument("out", type=pathlib.Path)
p.add_argument("--layers", type=int, default=5)
p.add_argument("--experts", type=int, default=8)
p.add_argument("--shape", type=int, nargs=3, default=[4, 8, 14])
p.add_argument("--t", type=int, default=873)
p.add_argument("--text", type=int, default=5120)
p.add_argument("--only-weights", action="store_true")
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
cfg = json.load(open(f"{original.UPSTREAM}/configs/magi2_preview.json"))
n = a.layers
arch = cfg["arch_config"]
arch["num_layers"] = n
arch["mm_layers"] = sorted({0, n - 1})
arch["moe_config"]["moe_layers"] = [i for i in range(1, n - 1)]
arch["moe_config"]["num_experts"] = a.experts
arch["text_in_channels"] = a.text
cfg["engine_config"].update(cp_size=1, ep_size=1)
json.dump(cfg, open(a.out / "config.json", "w"), indent=1)

import sys
sys.argv = sys.argv[:1]
c = Magi2Config(**cfg)
g = torch.Generator().manual_seed(7)
model = Transformer(c.arch_config).eval()
sd = {}
with torch.no_grad():
    for k, v in model.state_dict().items():
        r = torch.randn(v.shape, generator=g)
        if "norm" in k:
            r = 0.2 * r
        elif "bands" in k:
            r = v.float()
        elif "mhc_alpha" in k:
            r = 0.3 + 0.1 * r
        elif "mhc_bias" in k:
            r = 0.5 * r + (2 * torch.eye(4) if r.ndim == 2 else 0)
        elif "mhc_phi" in k:
            r = r / (v.shape[0] ** 0.5)
        elif "expert_bias" in k:
            r = 0.05 * r
        elif k.endswith("moe_mlp.gate"):
            r = r / 16
        elif "W_gate" in k or "W_up" in k or "W_down" in k:
            r = r / v.shape[1] ** 0.5
        elif v.ndim == 2 and "sinks" not in k:
            r = r / v.shape[1] ** 0.5
        sd[k] = r.to(v.dtype).contiguous()
save_file(sd, str(a.out / "model.safetensors"))
if a.only_weights:
    sys.exit()
run = dict(sd)
for k in sd:
    if k.endswith("expert_bias_ema"):
        run[k[:-4]] = sd[k]
model.load_state_dict(run)

t, h, w = a.shape
lat = torch.randn(1, 48, t, h, w, generator=g)
aud = torch.randn(1, 31, 64, generator=g)
txt = (torch.randn(1, 40, 5120, generator=g) * 2).bfloat16()
neg = (torch.randn(1, 57, 5120, generator=g) * 2).bfloat16()
proxy = Magi2DataProxy(c.evaluation_config.data_proxy_config)
s = Magi2PreviewSampler(model, proxy, "cpu", torch.bfloat16)
# what each layer hands on (rows: picture, sound, text of the prompt's branch, then of the other one),
# and the choice of one expert layer
inside = {}
def keep(name):
    return lambda mod, args, out: inside.__setitem__(name, out.float().contiguous())
for i, layer in enumerate(model.block.layers):
    layer.register_forward_hook(keep(f"layer_{i:02}"))
first = model.block.layers[1].mlp.moe_mlp
route = first._route
def routed(x):
    w, ids = route(x)
    inside["experts_01_weights"], inside["experts_01_ids"] = w.float().contiguous(), ids.int().contiguous()
    n = torch.zeros(ids.shape[0], a.experts, dtype=torch.int32)
    n.scatter_add_(1, ids.flatten(1), torch.ones_like(ids.flatten(1), dtype=torch.int32))
    inside["experts_01_tokens"] = n
    return w, ids
first._route = routed
with torch.inference_mode():
    mi = s.prepare_model_input(lat, aud, txt, neg, torch.zeros(1, 0, 64), t=torch.tensor(a.t))
    v, au = s.forward(mi)
save_file({"video_latent": lat[0].contiguous(), "audio_latent": aud[0].contiguous(),
           "prompt_embeds": txt[0].float().contiguous(), "null_prompt_embeds": neg[0].float().contiguous(),
           "t": torch.tensor([a.t / 1000.0])}, str(a.out / "inputs.safetensors"))
save_file({"cond_video": v[0].float().contiguous(), "uncond_video": v[1].float().contiguous(),
           "cond_audio": au[0].float().contiguous(), "uncond_audio": au[1].float().contiguous()},
          str(a.out / "original.safetensors"))
perm = torch.argsort(torch.cat([torch.tensor([0] * (t * h * w) + [1] * 31 + [2] * n) for n in (40, 57)]))
inside["row_order"] = perm.int()  # layers keep all rows of one kind together: row i was row_order[i]
save_file(inside, str(a.out / "inside.safetensors"))
print({"video std": v.float().std().item(), "audio std": au.float().std().item(),
       "cond-uncond": (v[0] - v[1]).float().std().item(), "MB": sum(x.nbytes for x in sd.values()) >> 20})

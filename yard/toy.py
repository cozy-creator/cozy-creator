"""toy.py OUT_DIR: a small model of the official MAGI-2 Flagship architecture with random weights, one step without guidance.

The official code runs unchanged; only FlashAttention is replaced by the same formula in plain PyTorch.
"""
import argparse, json, pathlib, sys, types
import torch, torch._dynamo, torch._inductor, safetensors.torch
IN32 = "--in32" in sys.argv  # the same weights and inputs, computed in 32 bits: the truth both sides are measured against
if IN32:
    sys.argv.remove("--in32"); BF16 = torch.bfloat16; torch.bfloat16 = torch.float32; torch.Tensor.bfloat16 = lambda self: self.float()
import os; UP = os.environ.get("MAGI2_FLAGSHIP_UPSTREAM", "/home/fidika/worktrees/magi-2-flagship-upstream")
sys.path.insert(0, UP)


def flash_attn_func(q, k, v, softmax_scale=None, return_attn_probs=False, chunk=2048):
    g = q.shape[2] // k.shape[2]
    q, k, v = q[0].float().transpose(0, 1), *(x[0].float().repeat_interleave(g, 1).transpose(0, 1) for x in (k, v))
    out, lse = [], []
    for a in range(0, q.shape[1], chunk):
        logits = q[:, a:a + chunk] @ k.transpose(1, 2) * softmax_scale
        lse.append(torch.logsumexp(logits, -1)); out.append(torch.softmax(logits, -1) @ v)
    return torch.cat(out, 1).transpose(0, 1)[None].bfloat16(), torch.cat(lse, 1)[None], None


import importlib.machinery
fa = types.ModuleType("flash_attn"); fa.__spec__ = importlib.machinery.ModuleSpec("flash_attn", None); fa.__version__ = "2.7.4"; fa.flash_attn_func = flash_attn_func; sys.modules["flash_attn"] = fa
from safetensors.torch import save_file
from inference.common.magi2_config import DataProxyConfig, ModelConfig
from inference.model.magi2 import Magi2Transformer
from inference.pipeline.data_proxy import References, Sequence

p = argparse.ArgumentParser(); p.add_argument("out", type=pathlib.Path); p.add_argument("--fps", type=float, default=12.5)
a = p.parse_args(); (a.out / "weights").mkdir(parents=True, exist_ok=True)
cfg = json.load(open(f"{UP}/configs/magi2.json")); arch = cfg["arch_config"]
arch.update(num_layers=3, mm_layers=[0, 2], intermediate_size=2048); arch["moe_config"].update(moe_layers=[1], num_experts=10)
json.dump(cfg, open(a.out / "config.json", "w"), indent=1)
m = Magi2Transformer(ModelConfig(**arch)).eval()
g, sd = torch.Generator().manual_seed(5), {}
for k, v in m.state_dict().items():
    x = torch.randn(v.shape, generator=g)
    if "norm" in k: x = 1 + 0.2 * x
    elif "expert_bias" in k: x = 0.05 * x
    elif "router" in k: x = x / 22
    elif "alpha" in k: x = 0.3 + 0.1 * x
    elif "bias" in k and v.ndim == 2 and v.shape == (4, 4): x = 0.5 * x + 2 * torch.eye(4)
    elif "phi" in k: x = x / max(v.shape) ** 0.5
    elif v.ndim >= 2 and "sinks" not in k: x = x / v.shape[-1] ** 0.5
    sd[k] = x.to(v.dtype).contiguous()
if IN32:
    from safetensors.torch import load_file
    torch.bfloat16 = BF16; sd = {k: v.float() for k, v in load_file(a.out / 'weights/model.safetensors').items()}; torch.bfloat16 = torch.float32
m.load_state_dict(sd); IN32 or save_file(sd, str(a.out / "weights" / "model.safetensors"))
t, h, w, n = 3, 4, 6, 11
lat, aud, txt = torch.randn(48, t, h, w, generator=g), torch.randn(n, 64, generator=g), (torch.randn(13, 5120, generator=g) * 2)
if IN32: txt = txt.to(BF16)
txt = txt.bfloat16()
inside = {}
for i, layer in enumerate(m.block.layers):
    layer.register_forward_hook(lambda mod, args, out, i=i: inside.__setitem__(f"layer_{i:02}", out.float().contiguous()))
    layer.attention.register_forward_pre_hook(lambda mod, args, i=i: inside.__setitem__(f"read_{i:02}", args[0].float().contiguous()))
    layer.attention.register_forward_hook(lambda mod, args, out, i=i: inside.__setitem__(f"attention_{i:02}", out.float().contiguous()))
    layer.mlp.register_forward_hook(lambda mod, args, out, i=i: inside.__setitem__(f"mlp_{i:02}", out.float().contiguous()))
moe = m.block.layers[1].mlp
moe = next(x for x in m.block.layers[1].modules() if hasattr(x, "_route")); route = moe._route
def routed(x):
    w_, ids = route(x); inside["experts_01_weights"], inside["experts_01_ids"] = w_.float().contiguous(), ids.int().contiguous(); return w_, ids
moe._route = routed
with torch.inference_mode():
    dp = DataProxyConfig(**cfg["evaluation_config"]["data_proxy_config"])
    s = Sequence(dp, grid=(t, h, w), fps=a.fps, stride=4, audio_len=n, text=txt, refs=References(), device=torch.device("cpu"))
    v, au = s.forward(m, lat, torch.full((t,), 0.875), aud, 0.75)
if IN32:
    torch.bfloat16 = BF16; save_file({"cond_video": v.contiguous(), "cond_audio": au.contiguous()}, str(a.out / 'truth.safetensors')); save_file(inside, str(a.out / 'inside-truth.safetensors')); sys.exit()
save_file({"video_latent": lat, "audio_latent": aud, "prompt_embeds": txt.float(), "t": torch.tensor([0.875]), "audio_t": torch.tensor([0.75])}, str(a.out / "inputs.safetensors"))
save_file({"cond_video": v.float().contiguous(), "cond_audio": au.float().contiguous()}, str(a.out / "original.safetensors"))
save_file(inside, str(a.out / "inside.safetensors"))
print("video std", v.std().item(), "audio std", au.std().item(), "MB", sum(x.nbytes for x in sd.values()) >> 20); print([k for k in sd if "layers.1." in k or "layers" not in k])

# All steps by the maker's own loop, from a seed's noise.
if not IN32:
    from inference.pipeline.pipeline import denoise, sample_noise
    grid, audio = (3, 4, 6), 16
    seq = Sequence(DataProxyConfig(**cfg["evaluation_config"]["data_proxy_config"]), grid=grid, fps=12.5, stride=4, audio_len=audio, text=txt, refs=References(), device=torch.device("cpu"))
    v, s = sample_noise((1, 48, *grid), seed=42, stream="base_video", device="cpu")[0], sample_noise((1, audio, 64), seed=42, stream="base_audio", device="cpu")[0]
    with torch.no_grad(): v, s = denoise(m, seq, video=v, audio=s, first_frame=None, steps=16, video_shift=7.0, audio_shift=3.0)
    save_file({"text": txt.float().contiguous(), "video": v.float().contiguous(), "audio": s.float().contiguous()}, str(a.out / "steps.safetensors")); print("all steps, spread", v.std().item(), s.std().item())

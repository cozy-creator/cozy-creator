"""truth.py TOY [--layers]: the official Preview (or, for a refiner toy, refiner) modules in 32 bits throughout, the same weights and inputs."""
import json, pathlib, sys
import original, torch
T = pathlib.Path(sys.argv[1]); sys.argv = sys.argv[:1]


class In32:
    """`torch` as the official file sees it, with bfloat16 meaning float32."""
    def __getattr__(self, n):
        return torch.float32 if n == "bfloat16" else getattr(torch, n)


original.preview.torch = In32()
torch.Tensor.bfloat16 = lambda self: self.float()
from safetensors.torch import load_file, save_file
from inference.common.magi2_config import Magi2Config
from inference.pipeline.preview_data_proxy import Magi2DataProxy
from inference.pipeline.sampler import Magi2PreviewSampler
cfg = json.load(open(T / "config.json")); cfg["arch_config"]["params_dtype"] = "float32"
c = Magi2Config(**cfg)
m = original.preview.Transformer(c.arch_config).eval().float()
sd = load_file(T / "weights/model.safetensors")
for k in list(sd):
    if k.endswith("expert_bias_ema"): sd[k[:-4]] = sd[k]
m.load_state_dict({k: v.float() for k, v in sd.items()})
d = load_file(T / "inputs.safetensors"); inside = {}
for i, l in enumerate(m.block.layers):
    l.register_forward_hook(lambda a, b, o, i=i: inside.__setitem__(f"layer_{i:02}", o.contiguous()))
s = Magi2PreviewSampler(m, Magi2DataProxy(c.evaluation_config.data_proxy_config), "cpu", torch.float32)
with torch.inference_mode():
    v, a = s.forward(s.prepare_model_input(d["video_latent"][None], d["audio_latent"][None], d["prompt_embeds"][None], d["null_prompt_embeds"][None], torch.zeros(1, 0, 64), t=d["t"][0] * 1000))
save_file({"cond_video": v[0].contiguous(), "uncond_video": v[1].contiguous(), "cond_audio": a[0].contiguous(), "uncond_audio": a[1].contiguous()}, T / "truth.safetensors")
save_file(inside, T / "inside-truth.safetensors")
b = load_file(T / "inside.safetensors") if (T / "inside.safetensors").exists() else {}
for k in inside:
    if k in b: print(k, f"16 bits against 32: {100 * ((b[k] - inside[k]).norm() / inside[k].norm()).item():.3f} %")

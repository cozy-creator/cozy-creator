"""theirs.py UPSTREAM WEIGHTS OUT: the maker's two decoders by the maker's code, in 32 bits and in 16, and our windows in time beside theirs."""
import json, sys, pathlib, numpy as np, torch
up, w, out = sys.argv[1:4]; sys.path.insert(0, up); out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
import original  # noqa: F401  (what the maker's code wants of a card)
from safetensors.torch import load_file, save_file
import inference.model.turbo_vaed as tv
real_load = torch.load; torch.load = lambda *a, **k: real_load(*a, **{**k, "weights_only": False})
student = tv.get_turbo_vaed(f"{w}/turbo_vae/TurboV3-Wan22-TinyShallow_7_7.json", f"{w}/turbo_vae/checkpoint.ckpt", "cpu", torch.float32)
mine, flag = student.state_dict(), load_file(f"{w}/vae/model.safetensors")
pick = lambda d: {k: v for k, v in d.items() if k.startswith("decoder.")}
a, b = pick(mine), pick(flag); both = set(a) & set(b)
print("DECODERS weights: the Preview's", len(a), "the separate file's", len(b), "names in one only:", sorted(set(a) ^ set(b))[:6])
off = [(float((a[k].float() - b[k].float()).norm() / a[k].float().norm().clamp_min(1e-12)), k) for k in both]
print("DECODERS weights that differ:", sum(o > 0 for o, _ in off), "of", len(both), "the most", sorted(off)[-3:])
print("DECODERS config", json.load(open(f"{w}/turbo_vae/TurboV3-Wan22-TinyShallow_7_7.json")))
print("DECODERS config of the file", json.load(open(f"{w}/vae/config.json")))
raw = torch.from_numpy(np.fromfile("decoders/crop.bin", dtype=np.float32).copy()).view(1, 48, 21, 16, 24)
spread, mean = (1 / student.scale[1]).view(1, 48, 1, 1, 1), student.scale[0].view(1, 48, 1, 1, 1)
small = raw[:, :, :3, :8, :8].contiguous()
with torch.no_grad():
    save = {"picture.in": small, "picture.out": student.decoder(small, is_first_chunk=True).contiguous()}
    z = raw[:, :, :16]
    theirs = student.decode((z - mean) / spread)
    windows = torch.zeros_like(theirs)
    step, over = 7, 1
    for at in range(0, 16, step):
        end = min(at + step + over + 1, 16); part = student.decoder(z[:, :, at:end], is_first_chunk=True); n = part.shape[2]
        for k in range(n):
            f = 4 * at + k; x = 1.0 if at == 0 or k >= 4 * over + 1 else (k + 1) / (4 * over + 2)
            windows[:, :, f] = (1 - x) * windows[:, :, f] + x * part[:, :, k]
        if end == 16: break
    d = ((theirs.clamp(-1, 1) - windows.clamp(-1, 1)) / 2).pow(2).mean((0, 1, 3, 4)); jump = lambda v: ((v[:, :, 1:] - v[:, :, :-1]) / 2).pow(2).mean((0, 1, 3, 4)).sqrt() * 255
    print("DECODERS our windows beside theirs, PSNR a frame:", " ".join(f"{float(-10 * torch.log10(x.clamp_min(1e-12))):.0f}" for x in d))
    whole = student.decoder(z, is_first_chunk=True); far = lambda v: " ".join(f"{float(-10 * torch.log10((((v.clamp(-1, 1) - whole.clamp(-1, 1)) / 2)[:, :, k].pow(2).mean()).clamp_min(1e-12))):.0f}" for k in range(v.shape[2]))
    print("DECODERS theirs beside the clip decoded at once:", theirs.shape[2], whole.shape[2], far(theirs[:, :, :whole.shape[2]])); print("DECODERS ours beside the clip decoded at once:", far(windows[:, :, :whole.shape[2]]))
    print("DECODERS change from frame to frame, theirs:", " ".join(f"{float(x):.1f}" for x in jump(theirs))); print("DECODERS change from frame to frame, ours:", " ".join(f"{float(x):.1f}" for x in jump(windows)))
    half = student.to(torch.bfloat16); save["picture.half"] = half.decoder(small.to(torch.bfloat16), is_first_chunk=True).float().contiguous()
    from inference.pipeline.audio_decoder import SAAudioFeatureExtractor
    ear = SAAudioFeatureExtractor(f"{w}/audio"); print("DECODERS sound", ear.sample_rate, ear.downsampling_ratio)
    s = torch.randn(1, 64, 8, generator=torch.Generator().manual_seed(3)); save |= {"sound.in": s, "sound.out": ear.decode(s).contiguous()}
    long = torch.randn(1, 64, 300, generator=torch.Generator().manual_seed(4)); whole = ear.decode(long); parts = []
    for at in range(0, 300, 128):
        to = min(at + 128, 300); first, last = max(at - 16, 0), min(to + 16, 300); parts.append(ear.decode(long[:, :, first:last])[:, :, (at - first) * 2048:(to - first) * 2048])
    print(f"DECODERS sound in parts as ours, from the whole: {float((torch.cat(parts, 2) - whole).norm() / whole.norm() * 100):.4f} %")
save_file({k: v.float() for k, v in save.items()}, str(out / "theirs.safetensors"))

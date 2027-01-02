"""On the check branch only. yard.py <MAGI-2 checkout> <Qwen3.5-27B's small files> <ear_vae folder> <base folder> <out>: what the maker's own code gives for
everything around the transformer: tokens, lengths, schedules, noise, places, Euler's steps, the sound, the captions' Markdown."""
import sys, types, json, pathlib, hashlib, math, torch, torch.nn.functional as F
import importlib.machinery
fake = types.ModuleType("flash_attn"); fake.__spec__ = importlib.machinery.ModuleSpec("flash_attn", None)
fake.flash_attn_func = lambda q, k, v, **_: F.scaled_dot_product_attention(*(t.transpose(1, 2).float() for t in (q, k, v))).transpose(1, 2).to(q.dtype)
fake.__version__ = "2.7.4"; sys.modules["flash_attn"] = fake
up, qwen, ear, base, out = map(pathlib.Path, sys.argv[1:6]); sys.path.insert(0, str(up)); out.mkdir(parents=True, exist_ok=True); here = pathlib.Path(__file__).parent
from safetensors.torch import save_file
from transformers import AutoProcessor
from inference.model.text_encoder import JointTextEncoder, RULES, USER_PROMPT_LABEL
from inference.prompt_enhancement.pe_markdown import render_markdown
from inference.pipeline import pipeline as P
from inference.pipeline.data_proxy import References, Sequence, _coords
from inference.common.magi2_config import load_config
from inference.model.ear_vae import AudioVAE
config = load_config(str(up / "configs/magi2.json")); ec = config.evaluation_config; say = {}
# the text as the encoder gets it
te = JointTextEncoder.__new__(JointTextEncoder); te.processor = AutoProcessor.from_pretrained(str(qwen), local_files_only=True)
for name in ("boat", "gym", "plain"):
    prompt = "A red fox runs 25 m through fresh snow, at 7:30. \"Hi!\"\n" if name == "plain" else (here / f"{name}.md").read_text()
    if name != "plain": assert prompt == render_markdown((here / f"{name}.json").read_text())
    for strip in (False, True):
        inputs, start = te._inputs(prompt.strip() if strip else prompt, []); ids = inputs["input_ids"][0].tolist()
        say[f"ids {name}{' stripped' if strip else ''}"] = {"start": start, "count": len(ids), "before": ids[:start], "first": ids[start:start + 12], "last": ids[-8:], "sha": hashlib.sha256(json.dumps(ids).encode()).hexdigest()}
        if strip: (out / f"{name}.ids.json").write_text(json.dumps({"start": start, "ids": ids}))
print("before, as text:", repr(te.processor.tokenizer.decode(say["ids boat"]["before"])))
# lengths
say["lengths"] = {f"{s} s at {f}": P.latent_lengths(s, f, 4) for s in (1, 5, 10, 15, 20, 29.5, 30) for f in (12.5, 25.0)}
# schedules
ts = torch.linspace(1.0, 0.0, 17, dtype=torch.float32); say["video_ts"], say["audio_ts"] = P._shift(ts, 7.0).tolist(), P._shift(ts, 3.0).tolist()
# noise of a 30-second film and of a small one
files = {}
for name, grid, a in (("film", (95, 32, 56), 1299), ("small", (3, 4, 6), 16)):
    v, s = P.sample_noise((1, 48, *grid), seed=42, stream="base_video", device="cpu")[0], P.sample_noise((1, a, 64), seed=42, stream="base_audio", device="cpu")[0]
    say[f"noise {name}"] = {"video": [v.flatten()[:6].tolist(), v.flatten()[-4:].tolist(), hashlib.sha256(v.numpy().tobytes()).hexdigest()], "audio": [s.flatten()[:6].tolist(), s.flatten()[-4:].tolist(), hashlib.sha256(s.numpy().tobytes()).hexdigest()]}
    if name == "small": files |= {"noise_video": v, "noise_audio": s}
# Euler's steps with a velocity that bends, by the maker's loop
class Bends:
    def forward(self, model, video, video_t, audio, audio_t): return (2 * video).sin() + 0.5 * (3 * video * video_t[0]).cos() - 0.3 * video, (2 * audio).sin() + 0.5 * (3 * audio * audio_t).cos() - 0.3 * audio
v, a = P.denoise(None, Bends(), video=files["noise_video"].clone(), audio=files["noise_audio"].clone(), first_frame=None, steps=16, video_shift=7.0, audio_shift=3.0); files |= {"made_video": v, "made_audio": a}
# places of the rows
for name, grid, a, l in (("film", (95, 32, 56), 1299, 40), ("small", (3, 4, 6), 16, 5)):
    c = torch.cat(_coords(ec.data_proxy_config, grid, 12.5, 4, a, l, References(), "cpu")); files[f"places_{name}"] = c[:: 97 if name == "film" else 1, :4].clone(); say[f"rows {name}"] = c.shape[0]
# the sound, with the published weights
vae = AudioVAE(str(ear), str(base / "audio_latent_stats.safetensors"), torch.device("cpu")); torch.manual_seed(3); z = torch.randn(96, 64); files |= {"sound_latents": z, "sound": vae.decode(z), "sound_mean": vae.mean.flatten(), "sound_std": vae.std.flatten()}
files["sound_before"] = vae.vae.transformers((z.T[None] * vae.std + vae.mean).permute(0, 2, 1))[0]
state = vae.vae.state_dict(); (out / "ear").mkdir(exist_ok=True); save_file({k: t.contiguous().clone() for k, t in state.items()}, out / "ear/model.safetensors"); print("ear:", len(state), [f"{k} {tuple(t.shape)}" for k, t in state.items() if not k.startswith(("encoder", "decoder"))][:24])
save_file({k: t.contiguous().float() for k, t in files.items()}, out / "yard.safetensors"); (out / "yard.json").write_text(json.dumps(say, indent=1)); print(json.dumps(say, indent=1)[:9000])

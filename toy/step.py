"""step.py <folder>: the toy's files as a film's step: step_001.safetensors with the original's numbers, truth.safetensors beside it."""
import sys, torch; from safetensors.torch import load_file, save_file
d = sys.argv[1]; i, o = load_file(d + "/inputs.safetensors"), load_file(d + "/original.safetensors")
save_file({"time": torch.cat([i["t"], i["audio_t"]]), "video_latent": i["video_latent"], "audio_latent": i["audio_latent"], **o}, d + "/film/step_001.safetensors"); save_file({"prompt_embeds": i["prompt_embeds"]}, d + "/film/inputs.safetensors")
x = load_file(d + "/inside.safetensors"); save_file({k: v.float() for k, v in x.items()}, d + "/inside-16.safetensors"); x = load_file(d + "/inside-truth.safetensors"); save_file({k: v.float().contiguous() for k, v in x.items()}, d + "/inside-truth.safetensors")

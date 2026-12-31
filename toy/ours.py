"""The original's weights under this crate's names: ours.py model.safetensors config.json out.safetensors"""
import json, sys, torch
from safetensors.torch import load_file, save_file
sd, c = load_file(sys.argv[1]), json.load(open(sys.argv[2]))["arch_config"]; H, E = c["moe_config"]["num_heads"], c["moe_config"]["num_experts"]
KINDS, out = ("video", "audio", "text"), {}
halves = lambda w: torch.cat([w[::2], w[1::2]])
for k, v in sd.items():
    p = k.split(".")
    if "moe_mlp" in p:
        what = p[-1]
        for h in range(H):
            to, mine = f"block.heads.{int(p[2]) * H + h}.", v[h * E:(h + 1) * E]
            name = dict(gate="gate", W_gate="gate_proj", W_up="up_proj", W_down="down_proj", expert_bias_ema="expert_bias").get(what)
            if name: out[to + (name if name == "expert_bias" else name + ".weight")] = mine.transpose(1, 2) if what[0] == "W" else mine
        continue
    if "bands" in k: continue
    if "phi_fused" in k: out[k + ".weight"] = v.T; continue
    if ".merge_linear" in k: out[k.replace("block.layers", "block.merges").replace("mlp.merge", "merge")] = v; continue
    outer = int(p[2]) in c["mm_layers"] if p[0] == "block" else False
    kinds = p[0] == "block" and p[-1] == "weight" and (outer or p[3] == "mlp" and (p[4] == "pre_norm" or "modality" in p[4]))
    for kind, part in zip(KINDS if kinds else [None], v.chunk(3) if kinds else [v]):
        if p[-2] in ("up_gate_proj", "shared_expert_fc1", "modality_specific_shared_expert_fc1"): part = halves(part)
        out[".".join(p[:-1] + [kind] + p[-1:]) if kind else k] = part
save_file({k: v.contiguous().clone() for k, v in out.items()}, sys.argv[3]); print(len(out), "tensors")

"""cr776_tiny.py make <folder>: a tiny Qwen3.6 with experts, written by Transformers with random weights in BF16, and the real tokenizer.
cr776_tiny.py judge <folder> <harness's out.json>...: how far Cozy's logits are from Transformers' at each place of its own text."""
import array, json, sys, urllib.request
import torch
from transformers import Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration
what, at, *outs = sys.argv[1:]
if what == "make":
    torch.manual_seed(776)
    text = dict(vocab_size=248320, hidden_size=256, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=256, max_position_embeddings=4096, linear_num_key_heads=2, linear_num_value_heads=4,
                linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4, moe_intermediate_size=256, shared_expert_intermediate_size=256, num_experts=8, num_experts_per_tok=2, full_attention_interval=4,
                tie_word_embeddings=False, eos_token_id=248044, bos_token_id=248044, rope_parameters=dict(rope_type="default", rope_theta=10000000, partial_rotary_factor=.25, mrope_section=[11, 11, 10], mrope_interleaved=True))
    vision = dict(depth=1, hidden_size=64, num_heads=4, intermediate_size=128, out_hidden_size=256, num_position_embeddings=2304, patch_size=16, spatial_merge_size=2, temporal_patch_size=2, deepstack_visual_indexes=[])
    model = Qwen3_5MoeForConditionalGeneration(Qwen3_5MoeConfig(text_config=text, vision_config=vision, image_token_id=248056, video_token_id=248057, vision_start_token_id=248053, vision_end_token_id=248054, tie_word_embeddings=False))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() >= 2: p.copy_(torch.randn_like(p) * (1.0 if "embed_tokens" in name else 3.0 / p.shape[-1] ** .5))
            elif "norm" in name and "visual" not in name and "linear_attn" not in name: p.copy_(torch.randn_like(p) * .2)
    model.to(torch.bfloat16)
    # In the form of the published originals, a bank a layer; `save_pretrained` of 5.14 writes every expert by itself.
    import os; from safetensors.torch import save_file; os.makedirs(at, exist_ok=True); model.config.architectures = ["Qwen3_5MoeForConditionalGeneration"]; model.config.save_pretrained(at); save_file({k: v.contiguous().clone() for k, v in model.state_dict().items()}, f"{at}/model.safetensors", metadata={"format": "pt"})
    for f in ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json", "chat_template.jinja"):
        urllib.request.urlretrieve(f"https://huggingface.co/Qwen/Qwen3.6-35B-A3B/resolve/995ad96eacd98c81ed38be0c5b274b04031597b0/{f}", f"{at}/{f}")
    print(sorted(k for k in model.state_dict() if "layers.0." in k and "visual" not in k)); sys.exit()
model = Qwen3_5MoeForConditionalGeneration.from_pretrained(at, dtype=torch.float32).eval(); bad = False
for out in outs:
    d = json.load(open(out)); got = torch.frombuffer(bytearray(open(out + ".logits", "rb").read()), dtype=torch.float32); steps = len(d["ids"]); got = got.reshape(steps, -1); ids = d["prompt_ids"] + d["ids"][:-1]
    with torch.no_grad(): want = model(input_ids=torch.tensor([ids])).logits[0, len(d["prompt_ids"]) - 1:]
    want = want[:, :got.shape[1]]; a, b = got.log_softmax(-1), want.log_softmax(-1); top = b.topk(40).indices; off = (a.gather(1, top) - b.gather(1, top)).abs(); same = (a.argmax(-1) == b.argmax(-1)).sum().item(); spread = (b.gather(1, top).max(-1).values - b.median(-1).values).mean().item()
    print(f"{out}: {steps} places, the 40 likeliest words are off by {off.mean():.4f} on average, {off.max():.4f} at most (the best is {spread:.1f} above the middle one); the same first word at {same}", flush=True); bad |= same < steps * .75
sys.exit(bad)

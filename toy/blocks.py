"""blocks.py <the maker's code> <text_encoder folder> <out> <32|16|8|8-16> <prompt file>...: the maker's tokens through transformers' Qwen3.5, one block in memory at a time.
-in behind any: what goes into those products is rounded to 8 bits too, 32 numbers at a time, as ggml's product does. 32 and 16: how it computes. 8: its linear weights and its table of words as ggml's Q8_0 would hold them, computed in 32 bits. 8-16: those, computed in 16. Text 0 is what isn't wanted."""
import sys, json, time, pathlib, importlib.util, torch, numpy as np
from safetensors import safe_open
up, ck, out, how, files = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), sys.argv[4], sys.argv[5:]; out.mkdir(parents=True, exist_ok=True)
IN = how.endswith("-in"); how = how.removesuffix("-in"); T = torch.float32 if how in ("32", "8") else torch.bfloat16; Q8 = how.startswith("8")
src = open(up + "/inference/pipeline/inference_engine.py").read(); i = src.index("DEFAULT_NEGATIVE_PROMPT = ("); g = {}; exec(src[i:src.index("NEGATIVE_PROMPT = os.environ")], g)
spec = importlib.util.spec_from_file_location("q", up + "/inference/model/qwen35.py"); q = importlib.util.module_from_spec(spec); spec.loader.exec_module(q)
from transformers import AutoConfig, AutoTokenizer, Qwen3_5TextModel
from tokenizers import Regex, pre_tokenizers
class Words(q.Qwen35TextEncoder):  # its own tokenizer, without its model
    def __init__(self, path):
        load, Qwen3_5TextModel.from_pretrained = Qwen3_5TextModel.from_pretrained, classmethod(lambda c, *a, **k: torch.nn.Identity())
        try: super().__init__(path, device="cpu", skip_layer=2)
        finally: Qwen3_5TextModel.from_pretrained = load
w = Words(str(ck)); texts = [g["DEFAULT_NEGATIVE_PROMPT"]] + [open(f).read().strip() for f in files]; ids = [w.tokenizer([w._normalize_prompt(t)], return_tensors="pt")["input_ids"] for t in texts]; print([x.shape[1] for x in ids], flush=True)
where = json.load(open(ck / "model.safetensors.index.json"))["weight_map"]; P = "model.language_model."
def held(x):
    """ggml's quantize_row_q8_0 and back."""
    b = x.float().reshape(-1, 32); m = b.abs().amax(1, keepdim=True) / 127; s = torch.where(m > 0, 1 / m, 0); r = b * s; r = torch.sign(r) * torch.floor(r.abs() + 0.5); return (r * m.half().float()).reshape(x.shape)
def weight(name, rows=None):
    with safe_open(ck / where[name], "pt") as f: x = f.get_slice(name)[:] if rows is None else torch.stack([f.get_slice(name)[int(r)] for r in rows])
    small = any(part in name for part in ("in_proj_a.", "in_proj_b.", "norm", "conv1d"))
    return (held(x) if Q8 and not small and x.ndim == 2 else x).to(T)
cfg = AutoConfig.from_pretrained(ck).text_config; cfg._attn_implementation = "sdpa"; cfg.use_cache = False
with torch.device("meta"): model = Qwen3_5TextModel(cfg).to(T).eval()
model.rotary_emb = type(model.rotary_emb)(cfg); LAST = cfg.num_hidden_layers - 3; kept = {}
class Done(Exception): pass
def comes(n):
    def hook(layer, *_): layer.load_state_dict({k: weight(f"{P}layers.{n}.{k}") for k in layer.state_dict()}, assign=True)
    return hook
def goes(n):
    def hook(layer, _, got):
        h = got[0] if isinstance(got, tuple) else got; kept[n] = h.detach()[0].clone(); layer.to("meta")
        if n == LAST: raise Done
    return hook
def rounded(_, got):
    x = got[0]; b = x.float().reshape(-1, 32); m = b.abs().amax(1, keepdim=True) / 127; return ((torch.round(torch.where(m > 0, b / m, 0)) * m).reshape(x.shape).to(x.dtype),) + tuple(got[1:])
if IN:
    which = [m for name, m in model.named_modules() if isinstance(m, torch.nn.Linear) and not name.endswith(("in_proj_a", "in_proj_b"))]; print("inputs rounded of", len(which), "products"); [m.register_forward_pre_hook(rounded) for m in which]
for n, layer in enumerate(model.layers): layer.register_forward_pre_hook(comes(n)); layer.register_forward_hook(goes(n))
for t, x in enumerate(ids):
    began = time.time(); kept.clear(); some, back = x[0].unique(return_inverse=True); table = weight(P + "embed_tokens.weight", some)
    try:
        with torch.inference_mode(): model(inputs_embeds=table[back][None], attention_mask=torch.ones_like(x), use_cache=False)
    except Done: pass
    np.save(out / f"{t}.npy", kept[LAST].float().numpy())
    # every block's rows, in 16 bits: to find the first that departs
    np.save(out / f"{t}-blocks.npy", torch.stack([kept[n] for n in range(LAST + 1)]).bfloat16().view(torch.int16).numpy()); print(how, t, tuple(kept[LAST].shape), f"{time.time() - began:.0f} s", flush=True)

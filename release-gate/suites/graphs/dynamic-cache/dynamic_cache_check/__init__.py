"""var-039 release-gate fixture: Transformers' token-by-token decode with a plain DynamicCache
against its one-pass forward on bf16 Qwen3.5-9B (1,271-token prompt, 48 decoded tokens).

Before the fix, Runtime's automatic CUDA graph capture failed to check `_clonable` on call 0 and
`_shallow` collapsed `DynamicCache.layers[i]` into its object identity at depth 2, so decode step 1
entered CUDA graph capture with the caller's live `DynamicCache`, replaced every attention layer's
`keys`/`values` with uninitialized graph-pool tensors, and fell back to eager with zeroed prompt
K/V (19.3 logit gap cold, 13.7 warm, 1.0 relative prompt K/V diff, Xid 13 in 44653603021).
"""

import json
from typing import cast

import msgspec
import torch
from cozy_runtime.author import App, Context
from cozy_runtime.vlm import VisionLM

app = App()

#: Repeating plain-English paragraph that produces a ~1,271-token prompt on Qwen3.5's tokenizer.
_PARAGRAPH = (
    "The lighthouse stood at the end of a long stone pier, its white tower streaked with rust where the iron rail met "
    "the wall. Every evening the keeper climbed the spiral stairs, counted the steps out of habit, and wiped the salt "
    "from the great lens before lighting the lamp. Ships passing in the dark never saw him, only the slow sweep of "
    "the beam across the water, but the fishermen in the harbour town said they could set their clocks by it. "
)
_TOKENS = 48


class Report(msgspec.Struct, frozen=True):
    detail: str


def _long_prompt(tokenizer: object) -> list[int]:
    """~1,271-token text prompt matching var-039's repro (44654637279)."""
    text = (
        "<|im_start|>user\n"
        + (_PARAGRAPH * 13)
        + "Summarize the keeper's evening routine in two sentences.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    encoded = tokenizer(text, add_special_tokens=False)  # type: ignore[operator]  # HF PreTrainedTokenizerBase
    return [int(i) for i in encoded["input_ids"]]


def _kv(cache: object) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Every attention layer's cached keys and values."""
    found: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for i, layer in enumerate(getattr(cache, "layers", ())):
        keys, values = getattr(layer, "keys", None), getattr(layer, "values", None)
        if isinstance(keys, torch.Tensor) and isinstance(values, torch.Tensor) and keys.numel():
            found[i] = (keys, values)
    return found


def _kv_rel(
    a: dict[int, tuple[torch.Tensor, torch.Tensor]],
    b: dict[int, tuple[torch.Tensor, torch.Tensor]],
    prompt: int,
) -> dict[str, dict[str, list[float]]]:
    """Largest relative row difference over prompt positions and decoded positions per layer."""
    rows: dict[str, dict[str, list[float]]] = {}
    for i in sorted(set(a) & set(b)):
        parts: dict[str, list[float]] = {}
        for name, x, y in (("k", a[i][0], b[i][0]), ("v", a[i][1], b[i][1])):
            n = min(x.shape[-2], y.shape[-2])
            xf, yf = x[..., :n, :].float(), y[..., :n, :].float()
            rel = ((xf - yf).norm(dim=-1) / xf.norm(dim=-1).clamp(min=1e-30)).amax(dim=(0, 1))
            parts[name] = [
                round(float(rel[:prompt].max()), 5),
                round(float(rel[prompt:].max()) if n > prompt else 0.0, 5),
            ]
        rows[str(i)] = parts
    return rows


def _decode(
    net: torch.nn.Module, prompt: list[int], made: list[int] | None
) -> tuple[torch.Tensor, dict[int, tuple[torch.Tensor, torch.Tensor]], list[int]]:
    """Transformers' token-by-token decode with a plain DynamicCache (no `author.retained`)."""
    device = cast(torch.device, net.device)
    logits: list[torch.Tensor] = []
    tokens: list[int] = []
    cache: object = None
    count = _TOKENS if made is None else len(made)
    with torch.inference_mode():
        step = net(
            input_ids=torch.tensor([prompt], device=device),
            use_cache=True,
            output_hidden_states=True,
            logits_to_keep=1,
        )
        for t in range(count):
            last = step.logits[0, -1].float()
            logits.append(last)
            token = int(last.argmax()) if made is None else made[t]
            tokens.append(token)
            cache = step.past_key_values
            if t + 1 < count:
                step = net(
                    input_ids=torch.tensor([[token]], device=device),
                    past_key_values=cache,
                    use_cache=True,
                    output_hidden_states=True,
                    logits_to_keep=1,
                )
        kv = {i: (k.clone(), v.clone()) for i, (k, v) in _kv(cache).items()}
    return torch.stack(logits).cpu(), kv, tokens


def _gap(a: torch.Tensor, b: torch.Tensor, skip: int = 1) -> dict[str, object]:
    """Logit agreement between one-pass forward `a` and token-by-token decode `b`."""
    a, b = a[skip:], b[skip:]
    diff = (a - b).abs().amax(-1)
    ta, tb = a.argmax(-1), b.argmax(-1)
    kl = (
        torch.log_softmax(a, -1).exp() * (torch.log_softmax(a, -1) - torch.log_softmax(b, -1))
    ).sum(-1)
    return {
        "positions": int(a.shape[0]),
        "max": round(float(diff.max()), 3),
        "mean": round(float(diff.mean()), 3),
        "tops_agree": int((ta == tb).sum()),
        "kl_mean": round(float(kl.mean()), 5),
        "kl_max": round(float(kl.max()), 5),
    }


@app.entrypoint(accelerator=True)
def check(ctx: Context, model: VisionLM) -> Report:
    """Cold and warm plain-DynamicCache decode vs one-pass forward on bf16 Qwen3.5-9B (var-039)."""
    net = model.pipe.components["model"]
    prompt = _long_prompt(model.processor.tokenizer)
    cold, cold_kv, made = _decode(net, prompt, None)
    inputs = torch.tensor([prompt + made[:-1]], device=net.device)
    with torch.inference_mode():
        out = net(
            input_ids=inputs,
            use_cache=True,
            output_hidden_states=True,
            logits_to_keep=len(made),
        )
    fwd = out.logits[0].float().cpu()
    fwd_kv = _kv(out.past_key_values)
    del out
    warm, warm_kv, _ = _decode(net, prompt, made)
    cold_row = _gap(fwd, cold, skip=1)
    cold_row["kv"] = _kv_rel(fwd_kv, cold_kv, len(prompt))
    warm_row = _gap(fwd, warm, skip=1)
    warm_row["kv"] = _kv_rel(fwd_kv, warm_kv, len(prompt))
    return Report(
        json.dumps({
            "gpu": torch.cuda.get_device_name(),
            "prompt_tokens": len(prompt),
            "tokens": len(made),
            "cold": cold_row,
            "warm": warm_row,
        })
    )

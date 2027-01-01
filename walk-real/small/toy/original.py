"""The official MAGI-2 Preview modules on any machine.

The official code is imported unchanged from its clone. Only what needs a Hopper card is
replaced, by the same formula in plain PyTorch: FlashAttention-3 (exact softmax plus
log-sum-exp in float32) and the Triton expert kernel (one expert after the other).
"""
import importlib.machinery, os, sys, types

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
UPSTREAM = os.environ.get("MAGI2_PREVIEW_UPSTREAM", "/home/fidika/worktrees/magi-2-upstream")
sys.path.insert(0, UPSTREAM)
import torch, torch._dynamo, torch._inductor  # before the stubs: torch looks for triton itself


if not torch.cuda.is_available():  # dry runs: some official files ask for a card by name
    _tensor = torch.tensor
    torch.tensor = lambda *a, **k: _tensor(*a, **({**k, "device": "cpu"} if "cuda" in str(k.get("device")) else k))


class _Any(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Any(name)

    def __call__(self, *a, **k):
        return a[0] if len(a) == 1 and callable(a[0]) and not k else (lambda f: f)


def _stub(name, **attrs):
    m = _Any(name)
    m.__spec__ = importlib.machinery.ModuleSpec(name, None)
    m.__path__ = []
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


def exact_attention(q, k, v, *, chunk=2048):
    """q, k, v: [s, h, d]. Returns the output and the log-sum-exp [h, s]."""
    s, h, d = q.shape
    out = torch.empty(s, h, d, dtype=torch.float32, device=q.device)
    lse = torch.empty(h, s, dtype=torch.float32, device=q.device)
    kt, vt = k.float().permute(1, 2, 0), v.float().transpose(0, 1)
    for a in range(0, s, chunk):
        logits = torch.matmul(q[a:a + chunk].float().transpose(0, 1), kt) * d ** -0.5
        lse[:, a:a + chunk] = torch.logsumexp(logits, -1)
        out[a:a + chunk] = torch.matmul(torch.softmax(logits, -1), vt).transpose(0, 1)
    return out.to(q.dtype), lse


try:
    import triton  # noqa: F401
    HAVE_TRITON = torch.cuda.is_available()
except ImportError:
    HAVE_TRITON = False
if not HAVE_TRITON:
    tl = _stub("triton.language", constexpr=int, float32=torch.float32)
    _stub("triton", language=tl, jit=lambda f: f)
_stub("flash_attn_interface", flash_attn_3_cuda=None)
_stub("magi_attn_extensions")
_stub("magi_attn_extensions.fa3_interface_with_sink", FA3VarlenFuncWithSink=None,
      fa3_func_with_sink=None, fa3_varlen_func_with_sink=None)
_stub("magi_compiler", magi_compile=lambda *a, **k: (lambda c: c),
      magi_register_custom_op=lambda *a, **k: (lambda f: f))
_stub("magi_compiler.api", magi_compile=lambda *a, **k: (lambda c: c), magi_register_custom_op=lambda *a, **k: (lambda f: f))
_stub("magi_compiler.config", CompileConfig=object)
if not hasattr(torch.library, "triton_op"):
    torch.library.triton_op = lambda *a, **k: (lambda f: f)
    torch.library.wrap_triton = lambda f: f

import inference.model.magi2_preview as preview  # noqa: E402

ATTENTION = exact_attention
EXPERT_INPUTS = None  # a function that rounds what goes into the experts' matrices
QKV_INPUTS = None  # a function that rounds q, k and v (after the rotation, one scale a row and head)
OTHER_ROUNDING = False  # 16-bit sums taken another way: what 16 bits scatter by themselves


def _varlen(q, k, v, *, cu_seqlens_q, sink, **_):
    out = torch.empty_like(q)
    c = cu_seqlens_q.tolist()
    for a, b in zip(c[:-1], c[1:]):
        x = (q[a:b], k[a:b], v[a:b])
        if QKV_INPUTS:
            x = tuple(QKV_INPUTS(t.float()).to(t.dtype) for t in x)
        o, lse = ATTENTION(*x)
        # softmax with one more key of logit `sink` and value 0
        share = torch.sigmoid(lse.T.float() - sink.reshape(1, -1).float())
        out[a:b] = (o.float() * share[..., None]).to(q.dtype)
    return out


def _experts(x, gather_ids, probs, expert_offsets, W_gate, W_up, W_down):
    s, h, d = x.shape
    e = (expert_offsets.numel() - 1) // h
    y = torch.zeros(s, h, d, dtype=torch.float32, device=x.device)
    off = expert_offsets.tolist()
    for i in range(h * e):
        a, b = off[i], off[i + 1]
        if a == b:
            continue
        ids, head = gather_ids[a:b].long(), i // e
        xe = x[ids, head].float()
        if EXPERT_INPUTS:
            xe = EXPERT_INPUTS(xe)
        g, u = xe @ W_gate[i].float(), xe @ W_up[i].float()
        if OTHER_ROUNDING:
            g, u = g.to(x.dtype).float(), u.to(x.dtype).float()
        g, u = g.clamp(max=7.0), u.clamp(-7.0, 7.0)
        hid = (g * torch.sigmoid(1.702 * g) * (u + 1)).to(W_down.dtype).float()
        if EXPERT_INPUTS:
            hid = EXPERT_INPUTS(hid)
        y[:, head].index_add_(0, ids, (hid @ W_down[i].float()) * probs[a:b, None])
    return y.to(x.dtype)


preview._fa3_varlen_func_with_sink_inference = _varlen
if HAVE_TRITON:
    import inference.flash_mh_moe.triton.mh_moe_fwd as fused
    # the official tile is for a Hopper card's shared memory; this one fits every card, the sums are the same
    fused._select_block_config = lambda: (64, 64, 32, 2, 4)
_official = preview._mh_moe_fwd


def _either(**a):
    return (_official if HAVE_TRITON and not (EXPERT_INPUTS or OTHER_ROUNDING) else _experts)(**a)


preview._mh_moe_fwd = _either

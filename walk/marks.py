"""Added to the nodes' package on the rental only (one import at the end of its __init__.py). COZY_MARKS=1: how long the card worked on each kernel, one line a step in marks.jsonl.
COZY_PROBE=1: in steps 1, 8 and 16, the error of other ways to compute attention and the experts on the clip's own numbers, in probe.jsonl. Without either, nothing is touched."""
import json, os, sys, time, traceback

import torch

OUT = os.environ.get("COZY_OUT", "/root/m/out")
STEP, RUN = [0], os.environ.get("COZY_RUN", "")


def write(file, **line):
    with open(os.path.join(OUT, file), "a") as f:
        f.write(json.dumps(dict(run=RUN, step=STEP[0], **line)) + "\n")


def percent(got, want):
    return round(100 * float((got.float() - want.float()).norm() / want.float().norm().clamp_min(1e-20)), 3)


# ---- times

class Marks:
    def __init__(self):
        self.free, self.seen = [], []

    def event(self):
        e = self.free.pop() if self.free else torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def around(self, name, call, *a, **k):
        first = self.event()
        try:
            return call(*a, **k)
        finally:
            self.seen.append((name, first, self.event()))

    def total(self):
        torch.cuda.synchronize()
        sums = {}
        for name, a, b in self.seen:
            n, ms = sums.get(name, (0, 0.))
            sums[name] = n + 1, ms + a.elapsed_time(b)
            self.free += [a, b]
        self.seen = []
        return {k: [n, round(ms, 1)] for k, (n, ms) in sorted(sums.items(), key=lambda x: -x[1][1])}


def by_kernel(marks, cls, prefix):
    launch = cls.__call__
    cls.__call__ = lambda self, name, *a: marks.around(f"{prefix}.{name}", launch, self, name, *a)


# ---- other ways to compute the same

def h256(x):
    """The rotation by 256 columns: H4 = 1 - 2 * the antidiagonal, four times, orthonormal."""
    h = 1 - 2 * torch.eye(4, device=x.device).flip(0)
    m = torch.kron(torch.kron(h, h), torch.kron(h, h)) / 16
    return (x.view(-1, 256) @ m.to(x.dtype)).view(x.shape)


def round8(x):
    """INT8 with one scale per row and 256 columns, and back."""
    y = x.view(len(x), -1, 256)
    s = (y.abs().amax(2, keepdim=True) / 127).clamp_min(1e-20)
    return (torch.round(y / s) * s).view(x.shape)


def act(gate, up):
    gate, up = gate.clamp(max=7.), up.clamp(-7., 7.)
    return gate * torch.sigmoid(1.702 * gate) * (up + 1)


def experts_by_hand(weights, x, tokens, w, counts, swap):
    """{way: result [T, 512]}. weights: gate/up [E, 4096, 512] with a scale per row, down [E, 512, 2048] with one per row, INT8."""
    (up, su, down, sd), x = weights, h256(x.float())
    ins = {"all 32 bits": (x, None), "8 bits in, 16 in the middle": (round8(x), "16"), "8 bits in, 8 in the middle": (round8(x), "8"), "16 bits in, 8 in the middle": (x.bfloat16().float(), "8")}
    out, at = {k: torch.zeros_like(x) for k in ins}, 0
    for e, n in enumerate(counts):
        if not n:
            continue
        t, some, at = tokens[at:at + n], w[at:at + n, None].float(), at + n
        a, b = (up[e].float() * su[e][:, None]).T, (down[e].float() * sd[e][:, None]).T
        for k, (y, mid) in ins.items():
            g, u = (y[t] @ a).chunk(2, 1)[::-1 if swap else 1]
            h = h256(act(g, u))
            h = round8(h) if mid == "8" else h.bfloat16().float() if mid else h
            out[k].index_add_(0, t, (h @ b) * some)
    return out


def probe_attention(S, attend, at_call, args):
    from .engine import other_attention as O
    q, key, v, sinks, at, choice, tau = args[:7]
    want = O.exact(q, key, v, sinks, at)
    sol = S.choose("sol", .9, -1., 0., "auto", 1, 10000, "")
    ways = {"16 bits": lambda: O.flash(q, key, v, sinks, at), "8 bits": lambda: O.attend(q, key, v, sinks, at, O.KITCHEN), "8 bits, no sink": lambda: O.attend(q, key, v, sinks * 0 - 60, at, O.KITCHEN),
            "sparse, tau 0.9": lambda: attend(q, key, v, sinks, at, sol, .9), "sparse, tau 1.0": lambda: attend(q, key, v, sinks, at, sol, 1.)}
    line = {}
    for name, way in ways.items():
        try:
            y = way()
            line[name] = [percent(y[:, at + 1:], want[:, at + 1:]), percent(y[:, :at], want[:, :at])]
        except Exception as e:                                       # noqa: BLE001 - the others still count
            line[name] = f"{type(e).__name__}: {str(e)[:120]}"
    write("probe.jsonl", what="attention", layer=at_call // 8, key_head=at_call % 8, rows=q.shape[1], sinks=[round(float(s), 2) for s in (sinks.min(), sinks.max())], picture_and_words=line)


def probe_experts(X, at_call, bank, src, head, tokens, weights, counts, sizes):
    x, counts = src[:, head].clone(), torch.as_tensor(counts).tolist()
    want, plain = X.apply(bank, x, tokens, weights, counts), X.plain(bank)
    best = None
    for swap in (False, True):
        ways = experts_by_hand((plain[0], bank[1], plain[1], bank[3]), x, tokens, weights, counts, swap)
        off = percent(want, ways["all 32 bits"])
        if best is None or off < best[0]:
            best = off, swap, ways
        if off < 5:
            break
    off, swap, ways = best
    exact, V = ways.pop("all 32 bits"), sizes[0]
    part = lambda y: [percent(y[:V], exact[:V]), percent(y[V:], exact[V:])]
    write("probe.jsonl", what="experts", layer=at_call // 16 + 2, head=head, rows=len(x), swapped=swap, picture_and_words={"their kernel": part(want), **{k: part(y) for k, y in ways.items()}})


def join():
    from .engine import cu, experts as X, model as M, sparse as S
    marks = Marks() if os.environ.get("COZY_MARKS") == "1" else None
    probe = os.environ.get("COZY_PROBE") == "1"
    calls = dict(attend=0, head=0)
    step, attend, add_head = M.Model.step, S.attend, X.add_head

    def timed_step(self, *a, **k):
        STEP[0] += 1
        calls.update(attend=0, head=0)
        torch.cuda.synchronize()
        began = time.time()
        try:
            return step(self, *a, **k)
        finally:
            if marks:
                write("marks.jsonl", in_pieces=bool(self.parts), wall_s=round((torch.cuda.synchronize(), time.time() - began)[1], 2), kernels=marks.total())
    M.Model.step = timed_step
    if marks:
        for module, prefix in ((X, "experts"), (cu, "rest")):
            for cls in {c for c in vars(module).values() if isinstance(c, type) and c.__module__ == module.__name__ and "__call__" in vars(c)}:
                by_kernel(marks, cls, prefix)
        S.attend = lambda *a, **k: marks.around("attention, other package", attend, *a, **k)
    if probe:
        def seen(name, every, run, call, args):
            at, calls[name] = calls[name], calls[name] + 1
            if STEP[0] in (1, 8, 16) and at % every == 0:
                try:
                    run(at)
                except Exception as e:                               # noqa: BLE001 - the clip goes on
                    write("probe.jsonl", what=name, failed="".join(traceback.format_exception(e))[-700:])
            return call()
        S.attend = lambda *a, **k: seen("attend", 4, lambda at: probe_attention(S, attend, at, a), lambda: attend(*a, **k), a)
        X.add_head = lambda *a, **k: seen("head", 9, lambda at: probe_experts(X, at, *a), lambda: add_head(*a, **k), a)
    print("COZY marks", bool(marks), "probe", probe, flush=True)


if os.environ.get("COZY_MARKS") == "1" or os.environ.get("COZY_PROBE") == "1":
    join()

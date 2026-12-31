"""The measuring part's arithmetic, without a card: the experts by hand against a second, slower way."""
import importlib.util, pathlib, re, torch
src = (pathlib.Path(__file__).parent / "marks.py").read_text(); n = {}; exec(src[:src.index("def join()")], n)
torch.manual_seed(0); E, T = 256, 96; up, su, down, sd = torch.randint(-90, 90, (E, 4096, 512), dtype=torch.int8), torch.rand(E, 4096) * 4e-4, torch.randint(-90, 90, (E, 512, 2048), dtype=torch.int8), torch.rand(E, 512) * 4e-4
x = torch.randn(T, 512).bfloat16(); picks = torch.stack([torch.randperm(E)[:8] for _ in range(T)]); w = torch.rand(T, 8)
order = picks.flatten().sort(stable=True)[1]; tokens, weights, counts = order // 8, w.flatten()[order], picks.flatten().bincount(minlength=E).tolist()
got = n["experts_by_hand"]((up, su, down, sd), x, tokens, weights, counts, False)
H = n["h256"]; assert torch.allclose(H(H(x.float())), x.float(), atol=1e-4), "the rotation is its own inverse"
want = torch.zeros(T, 512)
for t in range(T):
    for j in range(8):
        e = int(picks[t, j]); y = (up[e].float() * su[e][:, None]) @ H(x[t].float()); want[t] += w[t, j] * ((down[e].float() * sd[e][:, None]) @ H(n["act"](y[:2048], y[2048:])))
print("TRYOUT", {k: n["percent"](v, want) for k, v in got.items()})

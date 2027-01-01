"""words.py <the maker's code> <Qwen3.5 folder> <out> <prompt file>...: the maker's own class on the same prompts, in 32 and in 16 bits. words.py --compare <maker's> <ours>..."""
import sys, pathlib, numpy as np
if sys.argv[1] == "--compare":
    a = pathlib.Path(sys.argv[2]); worst = 0
    for f in sorted(a.glob("*-32.npy")):
        n = f.name.split("-")[0]; w = np.load(f); off = lambda x: f"{100 * np.linalg.norm(x - w) / np.linalg.norm(w):.3f} %"
        said = [f"the maker in 16 bits {off(np.load(a / f'{n}-16.npy'))}"]
        for o in map(pathlib.Path, sys.argv[3:]):
            if not (o / f"{n}.f32").exists(): said.append(f"{o.name} MISSING"); continue
            x = np.fromfile(o / f"{n}.f32", np.float32).reshape(-1, w.shape[1]); same = (o / f"{n}.txt").read_text() == (a / f"{n}.txt").read_text()
            said.append(f"{o.name}: text {'the same' if same else 'NOT THE SAME'}, " + (f"{len(x)} tokens, NOT THE SAME NUMBER" if len(x) != len(w) else f"{off(x)}, without the first token {100 * np.linalg.norm((x - w)[1:]) / np.linalg.norm(w[1:]):.3f} %, worst token {100 * (np.linalg.norm(x - w, axis=1) / np.linalg.norm(w, axis=1)).max():.2f} %"))
        print(f"WORDS {n}, {len(w)} tokens: " + "; ".join(said))
    sys.exit()
if sys.argv[1] == "--kept":
    for f in sorted(pathlib.Path(sys.argv[2]).glob("*.f32")):
        w = np.fromfile(f, np.float32).reshape(-1, 5120); x = np.fromfile(pathlib.Path(sys.argv[3]) / f.name, np.float32).reshape(-1, 5120); n = min(len(w), len(x) - 2); x, w = x[:n], w[:n]; each = 100 * np.linalg.norm(x - w, axis=1) / np.linalg.norm(w, axis=1)
        print(f"KEPT {f.stem}: the first {n} tokens, {100 * np.linalg.norm(x - w) / np.linalg.norm(w):.2f} % off; a token's median {np.median(each):.2f}, worst {each.max():.2f} (token {each.argmax()}): {[round(float(e), 1) for e in each]}")
    sys.exit()
import torch; sys.path.insert(0, sys.argv[1]); src = open(sys.argv[1] + "/inference/pipeline/inference_engine.py").read(); i = src.index("NEGATIVE_PROMPT ="); import ast
line = next(n for n in ast.parse(src).body if isinstance(n, ast.Assign) and n.targets[0].id == "DEFAULT_NEGATIVE_PROMPT"); none = eval(compile(ast.Expression(line.value), "upstream", "eval"), {})
import importlib.util; spec = importlib.util.spec_from_file_location("q", sys.argv[1] + "/inference/model/qwen35.py"); q = importlib.util.module_from_spec(spec); spec.loader.exec_module(q)
out = pathlib.Path(sys.argv[3]); texts = [none] + [open(p).read().strip() for p in sys.argv[4:]]
for bits, t in ((32, torch.float32), (16, torch.bfloat16)):
    e = q.Qwen35TextEncoder(sys.argv[2], device="cpu", precision=t, skip_layer=2)
    for n, x in enumerate(texts):
        h = e.encode(x)[0].float().numpy(); np.save(out / f"{n}-{bits}.npy", h); (out / f"{n}.txt").write_text(e._normalize_prompt(x)); print("MAKER", bits, n, h.shape, flush=True)

"""drive.py <run> ...: every run starts ComfyUI afresh, gives it one or more graphs, and leaves in out/: the films, <run>.json (times by part, peaks, the nodes' own report, settings), <run>.log.
Runs: old | probe | <scene>-dense | <scene>-sparse | walk"""
import asyncio, json, os, pathlib, shutil, signal, subprocess, sys, time

import aiohttp

R = pathlib.Path(__file__).parent; OUT, C, URL = R / "out", R / "comfy", "127.0.0.1:8188"
TEXT, VAE, SEED, RAM = "qwen3.5_27b_w4a8_int.safetensors", "wan2.2_vae.safetensors", 42, 56
FULL = "4*16"; PROBED = "4*1+1.58*6+4*1+1.58*7+4*1"
say = lambda *a: print(time.strftime("%T", time.gmtime()), *a, flush=True)
node = lambda kind, **i: dict(class_type=kind, inputs=i)


def end(samples, name):
    """From the sampler's numbers to a film."""
    return {"d": node("MAGI2HomeDecode", samples=samples, vae=["v", 0], video="all", drop_last_frames=True, decoding="auto", clean_cuts=True),
            "c": node("CreateVideo", images=["d", 0], fps=["d", 2], audio=["d", 1], bit_depth="auto", color_space="sRGB", chroma_subsampling="auto", codec="none"),
            "s": node("SaveVideo", video=["c", 0], filename_prefix=f"cozy/{name}", format="mp4", codec="auto", **{"format.codec": "auto"})}


def film(name, prompt, seconds, method, bits, **attention):
    g = {"m": node("MAGI2HomeLoadModel", experts="magi2_1-2-4bit.safetensors", trunk="auto", ram_gb=0, trunk_layers=-1, card_gb=-1., ssd_gb_s=0., read_ahead="auto", retries=3, unload_models=True, self_test=True, keep_timings=True,
                   keep_free_gb=1., min_bits="auto", piece_tokens=0, waiting_tokens=-1, trunk_from_ssd="auto", resume=False, max_ram_gb=RAM),
         "t": node("MAGI2HomeTextEncode", text_encoder=TEXT, prompt=(R / f"{prompt}.md").read_text()), "v": node("VAELoader", vae_name=VAE),
         "l": node("MAGI2HomeEmptyLatent", width=896, height=512, seconds=float(seconds), fps=12.5, frame_fit="crop", batch_size=1)}
    model = ["m", 0]
    if method != "full":
        g["a"] = node("MAGI2HomeAttention", **{**dict(model=model, method=method, tau=0., tau_noise=-1., keep=0., extra_tokens="auto", first_step=0, last_step=10000, full_layers="auto"), **attention}); model = ["a", 0]
    g["k"] = node("MAGI2HomeKSamplerAdvanced", model=model, add_noise="enable", noise_seed=SEED, steps=16, cfg=1., sampler_name="euler", scheduler="simple", positive=["t", 0], latent_image=["l", 0], start_at_step=0, end_at_step=10000,
                  return_with_leftover_noise="disable", quality="balanced", bits=bits, video_shift=7., audio_shift=3.)
    return {**g, "r": node("PreviewAny", source=["k", 2]), "f": node("MAGI2HomeSaveLatent", samples=["k", 0], filename_prefix=f"cozy/{name}", keep_workflow=False), **end(["k", 0], name)}


def refined(name, prompt, samples, more):
    return {"t": node("MAGI2HomeTextEncode", text_encoder=TEXT, prompt=(R / f"{prompt}.md").read_text()), "v": node("VAELoader", vae_name=VAE), **more,
            "x": node("MAGI2HomeRefiner", samples=samples, positive=["t", 0], refiner="auto", size="about 2.1 times", seed=SEED, noise=220, text="plain prompt", seconds_at_once=0.), **end(["x", 0], name)}


def again(name, prompt):
    """The refiner on a film that this run has just made."""
    file = max((C / "output/latents/cozy").glob(f"{name}_*.latent"), key=os.path.getmtime)
    return refined(f"{name}-refined", prompt, ["o", 0], {"o": node("MAGI2HomeLoadLatent", file=f"cozy/{file.name}")})


def from_file(name):
    shutil.copy(R / "films" / f"{name}.mp4", C / "input" / f"{name}.mp4")
    return dict(i=node("LoadVideo", file=f"{name}.mp4"), e=node("MAGI2HomeEncodeClip", video=["i", 0], vae=["v", 0], fps=12.5, width=0, height=0))


def graphs(run):
    """[(name, what makes its graph)], in one ComfyUI."""
    if run == "old":
        return [(f"{n}-refined", lambda n=n: refined(f"{n}-refined", n, ["e", 0], from_file(n))) for n in ("violin-maker", "free-runner", "lighthouse", "glassblower")]
    if run == "walk":                                                # without a card: what the processor can do, and the graphs of all other runs up to their first need of a card
        return [("walk", lambda: {"v": node("VAELoader", vae_name=VAE), **from_file("small"), "f": node("MAGI2HomeSaveLatent", samples=["e", 0], filename_prefix="cozy/walk", keep_workflow=False), **end(["e", 0], "walk")}),
                ("walk-again", lambda: {"v": node("VAELoader", vae_name=VAE), "o": node("MAGI2HomeLoadLatent", file=f"cozy/{max((C / 'output/latents/cozy').glob('walk_*.latent')).name}"), **end(["o", 0], "walk-again")}),
                ("lighthouse-refined", lambda: refined("lighthouse-refined", "lighthouse", ["e", 0], from_file("lighthouse"))),
                ("trumpet-sparse", lambda: film("trumpet-sparse", "trumpet", 30, "sol", FULL, tau=1.)), ("probe", graphs("probe")[0][1]), ("greenhouse-dense", graphs("greenhouse-dense")[0][1]),
                ("walk-refined", lambda: again("walk", "greenhouse"))]
    if run == "probe":
        return [(run, lambda: film(run, "pancake", 5, "kitchen (8-bit)", PROBED, first_step=1, full_layers=""))]
    scene, way = run.split("-")
    return [(run, lambda: film(run, scene, 30, {"dense": "full", "sparse": "sol"}[way], FULL, tau=1.)), (f"{run}-refined", lambda: again(run, scene))]


def peaks(rows, a, b):
    some = [r for r in rows if a <= r[0] <= b]
    return dict(card_gib=round(max((r[1] for r in some), default=0) / 1024, 2), ram_gb=round(max((r[4] for r in some), default=0), 1), card_busy=round(sum(r[2] for r in some) / max(1, len(some))), watts=round(sum(r[3] for r in some) / max(1, len(some))))


def tree(pid):
    """GB of RAM of ComfyUI and what it started. Pages of files that are only mapped don't count."""
    try:
        kids = open(f"/proc/{pid}/task/{pid}/children").read().split()
        at = dict(l.split(":", 1) for l in open(f"/proc/{pid}/status") if ":" in l)
        return sum(int(at.get(k, "0").split()[0]) for k in ("RssAnon", "RssShmem")) / 1e6 + sum(map(tree, kids))
    except OSError:
        return 0.


async def watch(pid, rows):
    while True:
        try:
            p = await asyncio.create_subprocess_exec("nvidia-smi", "--query-gpu=memory.used,utilization.gpu,power.draw", "--format=csv,noheader,nounits", stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            v = [float(x) for x in (await p.communicate())[0].decode().split("\n")[0].split(",")]
        except (OSError, ValueError):
            v = [0., 0., 0.]
        rows.append((time.time(), *v, tree(pid))); await asyncio.sleep(.5)


async def one(s, ws, name, graph, rows):
    """Gives ComfyUI one graph and waits for it -> what happened."""
    began, kinds, parts, now = time.time(), {k: v["class_type"] for k, v in graph.items()}, [], None
    async with s.post(f"http://{URL}/prompt", json=dict(prompt=graph, client_id="cozy")) as r:
        body = await r.json()
        if r.status != 200:
            return dict(failed="refused: " + json.dumps(body)[:1500])
    me = body["prompt_id"]
    async for m in ws:
        if m.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
            return dict(failed="ComfyUI is gone", seconds=round(time.time() - began, 1))
        if m.type != aiohttp.WSMsgType.TEXT:
            continue
        d = json.loads(m.data); kind, d = d["type"], d.get("data") or {}
        if d.get("prompt_id") != me:
            continue
        if kind in ("executing", "execution_success", "execution_error", "execution_interrupted"):
            t = time.time()
            if now:
                parts.append((now[0], round(t - now[1], 1), peaks(rows, now[1], t)))
            now = (kinds.get(d.get("node"), str(d.get("node"))), t) if kind == "executing" and d.get("node") else None
            if kind == "execution_error":
                return dict(failed=f"{d.get('node_type')}: {d.get('exception_type')}: {str(d.get('exception_message'))[:900]}", parts=parts, seconds=round(t - began, 1))
            if kind != "executing":
                break
    else:
        return dict(failed="ComfyUI is gone", seconds=round(time.time() - began, 1), parts=parts)
    took = round(time.time() - began, 1); await asyncio.sleep(1)
    async with s.get(f"http://{URL}/history/{me}") as r:
        h = (await r.json())[me]
    said = [t for o in h["outputs"].values() for t in (o.get("text") or []) if isinstance(t, str)]
    for f in (C / "output").rglob(f"{name}_*"):
        if f.suffix in (".mp4", ".latent"):
            shutil.copy(f, OUT / f"{name}{f.suffix}")
    return dict(seconds=took, parts=parts, peaks=peaks(rows, began, time.time()), said=said, status=h["status"].get("status_str"))


async def main(run):
    env = {**os.environ, "COZY_RUN": run, "COZY_OUT": str(OUT), "COZY_MARKS": str(int(run.startswith("greenhouse") or run == "walk")), "COZY_PROBE": str(int(run in ("probe", "walk"))), "COMFYUI_DISABLE_PRODUCT_TIPS": "1", "HF_HUB_OFFLINE": "1"}
    log = open(OUT / f"{run}.log", "w")
    p = subprocess.Popen([str(R / "v/bin/python"), "main.py", "--listen", "127.0.0.1", "--port", "8188", "--disable-auto-launch", "--offline", *os.environ.get("COMFY_ARGS", "").split()], cwd=C, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    rows, done = [], {}; w = asyncio.create_task(watch(p.pid, rows)); t = time.time()
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=5)) as s:
            while True:
                try:
                    async with s.get(f"http://{URL}/system_stats") as r:
                        stats = await r.json(); break
                except aiohttp.ClientError:
                    if p.poll() is not None or time.time() - t > 300:
                        say(f"NEWS {run}: ComfyUI didn't start"); return 1
                    await asyncio.sleep(1)
            say(f"{run}: ComfyUI is up after {time.time() - t:.0f} s")
            async with s.ws_connect(f"ws://{URL}/ws?clientId=cozy", max_msg_size=0) as ws:
                for name, make in graphs(run):
                    say(f"start {name}")
                    try:
                        g = make()
                    except Exception as e:                           # noqa: BLE001 - e.g. no film to go on from
                        done[name] = dict(failed=f"no graph: {type(e).__name__}: {e}"); say(f"NEWS {name}: {done[name]['failed']}"); continue
                    done[name] = r = await one(s, ws, name, g, rows)
                    json.dump(dict(run=run, seed=SEED, ram_gb=RAM, system=stats, graphs=done, settings={k: {a: b for a, b in v["inputs"].items() if a != "prompt"} for k, v in g.items()}), open(OUT / f"{run}.json", "w"), indent=1)
                    say(f"NEWS {name}: {r['failed'][:700]}" if "failed" in r else f"NEWS done {name}: {r['seconds']} s, " + ", ".join(f"{a} {b}" for a, b, _ in r["parts"] if b >= 1) + f"; peaks {r['peaks']}")
                    for t_ in r.get("said", []):
                        (OUT / f"{name}.report.txt").write_text(t_)
                    if ws.closed or p.poll() is not None:
                        break
    finally:
        w.cancel(); (OUT / f"{run}.samples.csv").write_text("\n".join(f"{r[0]:.1f},{r[1]:.0f},{r[2]:.0f},{r[3]:.0f},{r[4]:.2f}" for r in rows))
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(40)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL); p.wait()
        log.close()
    return int(any("failed" in r for r in done.values()))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); sys.exit(max([asyncio.run(main(run)) for run in sys.argv[1:]]))

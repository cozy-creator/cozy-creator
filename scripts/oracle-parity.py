#!/usr/bin/env python3
"""Compare warm Cozy and fal renders, with optional Playwright Canvas rewrites.

Run in a fresh output directory with Pillow installed. For --rewrite or
--native also install Playwright and Chrome, and use the same named machine
for the project and the renderer. Reports require visual review. Undisclosed
provider settings count as unverified and --require-matched rejects them.
"""
from __future__ import annotations

import argparse, base64, io, json, mimetypes, os, re, shutil, subprocess, tempfile, textwrap, time, urllib.error, urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict
from PIL import Image, ImageDraw, ImageFont


class JobSpec(TypedDict):
    name: str
    refs: list[Path]
    cozy_prompt: str
    fal_prompt: str


class ParityRow(JobSpec):
    cozy: dict[str, object]
    fal: dict[str, object]


@dataclass(frozen=True)
class ModelSpec:
    cozy: str
    fal_t2i: str | None
    fal_edit: str | None
    ref_style: str   # "picture" | "image" | "image_u" | "natural"
    mode: str        # "minimax" | "standard" | "ideogram" | "fibo" | "flux2"
    turbo: bool | None = None
    mp: int = 1


MODELS: dict[str, ModelSpec] = {
    "minimax-h3-image": ModelSpec("minimax-h3-image/generate", "minimax/h3-image/text-to-image", "minimax/h3-image/edit", "picture", "minimax", None, 4),
    "qwen-image-2": ModelSpec("qwen-image-2/image", "fal-ai/qwen-image-2/text-to-image", "fal-ai/qwen-image-2/edit", "image", "standard", False, 1),
    "ideogram-4-6": ModelSpec("ideogram-4-6/image", "ideogram/v4.6", "ideogram/v4.6/edit", "natural", "ideogram", None, 1),
    "fibo-2": ModelSpec("fibo-2/image", "bria/fibo-2/generate", "bria/fibo-2/edit", "image_u", "fibo", False, 1),
    "flux-2": ModelSpec("flux-2/image", "fal-ai/flux-2/klein/9b", "fal-ai/flux-2/klein/9b/edit", "natural", "flux2", True, 1),
    "flux.3-klein": ModelSpec("flux.3-klein/image", "blackforestlabs/flux-3/klein/text-to-image", "blackforestlabs/flux-3/klein/edit-image", "natural", "standard", True, 1),
    # Both fal Instruct endpoints returned HTTP 410 on 2026-12-17.
    "hunyuan-image-3": ModelSpec("hunyuan-image-3/image", None, None, "natural", "standard", False, 1),
    "krea-2": ModelSpec("krea-2/image", "fal-ai/krea-2/turbo", None, "natural", "standard", True, 1),
}

# Hard, detailed, out-of-distribution 5-prompt smoke pack.
PROMPTS: dict[str, tuple[list[str], bool, str]] = {
    "t2i": ([], False, (
        "Low three-quarter editorial photograph inside a cramped attic workshop: on the left, a left-handed "
        "elderly Japanese clockmaker wearing brass flip-down jeweler's loupes over round spectacles carefully "
        "tightens a tiny copper gear inside a translucent hand-blown glass-bellied mechanical octopus resting "
        "on a scarred oak workbench scattered with watch springs; on the right edge of the bench, an angled "
        "antique brass hand-mirror clearly reflects a sleeping three-legged calico cat curled atop a stack of "
        "forest-green clothbound ledgers behind the camera. Harsh warm 2700K gooseneck desk-lamp rim light from "
        "above-left collides with cold blue twilight snow-light through a frosted dormer window on the right; "
        "crisp glass caustics, authentic skin texture, 35mm film grain, no text."
    )),
    "poster": ([], False, (
        "Bold 1970s Swiss-Constructivist woodblock travel poster on textured cream rag paper in deep indigo, "
        "vermilion red, and ochre ink. Top headline in heavy condensed uppercase sans-serif: \"NOCTURNE 04\". "
        "Centered geometric composition of a stark total lunar eclipse ring directly above a stepped brutalist "
        "observatory telescope tower framed by diagonal radar gridlines. Beneath the tower in crisp medium "
        "uppercase: \"KYOTO OBSERVATORY\", and on a smaller line below: \"19.11.1974 · ¥850\". In the bottom-right "
        "corner, a small 12-degree rotated vermilion rectangular stamp badge reading exactly \"ENTRY GATE B\". "
        "Crisp ink registration, subtle woodgrain texture, strictly those exact words and zero extra text."
    )),
    "edit": (["gedit_ps_human_ccffdca80bf93b14a3533eb46829300f_ref1.jpg"], True, (
        "Edit {ref1}: cleanly shave his entire beard and mustache completely off so his jawline and chin are "
        "smooth bare skin; change his expression to an intense furrowed-brow side glance looking sharply to the "
        "left with tense lips; replace his white t-shirt with a rain-damp charcoal wool peacoat with upturned "
        "collar; and transform the lighting and setting to a dark rain-streaked night street with harsh cyan and "
        "amber wet windshield neon reflections across his wet face and coat. Keep his exact facial identity, "
        "eyes, nose, and hair unchanged."
    )),
    "multi_char": (["oc_multi_character_0103_ref1.jpg", "oc_multi_character_0103_ref2.jpg"], False, (
        "Dynamic low-angle 28mm wide candid photograph inside a crowded Tokyo arcade at night, crouching "
        "side-by-side on a rain-slicked checkered floor in front of a glowing magenta-and-cyan glass UFO claw "
        "machine packed with capsule plushies: the young man from {ref1}, wearing a worn mustard canvas utility "
        "jacket over a dark knit top, leans forward intently pointing her finger at a yellow plush inside the "
        "glass, while the blonde toddler from {ref2} in his crisp white collared shirt presses both palms curiously against "
        "the glass looking upward at the descending metal claw. Harsh mixed neon rim light, wet floor "
        "reflections, shallow depth of field. Preserve both subjects' exact faces, hair, and identities unchanged."
    )),
    "same_subject": (["oc_single_character_0001_ref1.jpg"], False, (
        "Realistic natural studio photography character turnaround and expression reference sheet of the exact "
        "same person from {refs_all} on a completely empty plain seamless white studio background, evenly lit "
        "with soft diffused neutral daylight. Uncluttered single-frame layout: on the left, a full-body standing "
        "neutral front view from head to shoes in plain dark fitted athletic basics; in the center, a full-body "
        "standing neutral back view showing hair and silhouette from behind; stacked vertically on the right, "
        "three tight facial expression close-ups of the same person showing (top) a furious angry scowl with "
        "deeply furrowed brows, (middle) a deadpan serious neutral gaze, and (bottom) a confident lopsided smirk. "
        "Crisp 85mm studio realism, consistent identity across all five views, strictly ZERO text labels, ZERO "
        "borders, and ZERO captions."
    )),
}


def load_fal_key() -> str:
    if key := os.environ.get("FAL_API_KEY", "").strip():
        return key
    env_path = Path.home() / "cozy_v2" / "tensorhub" / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip().startswith("FAL_API_KEY="):
                return line.split("=", 1)[1].strip().strip("\"'")
    return ""


def default_refs_dir() -> Path:
    rel = Path("reports/sota-hard-benchmark-v01-assets/refs")
    for base in (Path(__file__).resolve().parent.parent, Path.home() / "cozy_v2"):
        if (base / rel).is_dir():
            return base / rel
    return Path(__file__).resolve().parent.parent / rel


def fal_ref_tags(n: int, style: str) -> list[str]:
    if style == "picture":
        return [f"<Picture {i}>" for i in range(1, n + 1)]
    if style == "image":
        return ["the input image"] if n == 1 else [f"<image{i}>" for i in range(1, n + 1)]
    if style == "image_u":
        return ["the input image"] if n == 1 else [f"<image_{i}>" for i in range(1, n + 1)]
    return ["the image"] if n == 1 else [f"image {i}" for i in range(1, n + 1)]


def format_cozy_prompt(tmpl: str, n: int, edit_role: bool) -> str:
    if n == 0:
        return tmpl
    tags = [f"<edit:ref{i}>" if (i == 1 and edit_role) else f"<ref{i}>" for i in range(1, n + 1)]
    subs = {f"ref{i}": t for i, t in enumerate(tags, 1)}
    subs["refs_all"] = ", ".join(tags[:-1]) + f", and {tags[-1]}" if n > 1 else tags[0]
    return tmpl.format(**subs)


def cozy_to_fal_tags(text: str, n: int, style: str) -> str:
    for i, tag in enumerate(fal_ref_tags(n, style), 1):
        text = text.replace(f"<edit:ref{i}>", tag).replace(f"<ref{i}>", tag)
    return text


def build_fal_payload(spec: ModelSpec, prompt: str, refs: list[Path], seed: int) -> tuple[str | None, dict[str, object]]:
    if refs:
        if not spec.fal_edit:
            return None, {}
        urls = [f"data:{mimetypes.guess_type(p.name)[0] or 'image/jpeg'};base64,{base64.b64encode(p.read_bytes()).decode('ascii')}" for p in refs]
        if spec.mode == "ideogram":
            body: dict[str, object] = {"prompt": prompt, "image_url": urls[0], "quality": "medium", "seed": seed, "num_images": 1}
            return spec.fal_edit, (body | {"reference_image_urls": urls[1:]} if len(urls) > 1 else body)
        if spec.mode == "fibo":
            return spec.fal_edit, {"instruction": prompt, "image_urls": urls, "seed": seed}
        body = {"prompt": prompt, "image_urls": urls, "output_format": "png", "num_images": 1}
        if spec.mode == "minimax":
            return spec.fal_edit, body | {"image_size": "auto"}
        extra: dict[str, object] = {"num_inference_steps": 4} if spec.mode == "flux2" else {"enable_prompt_expansion": False}
        return spec.fal_edit, body | {"seed": seed} | extra
    if spec.mode == "minimax":
        return spec.fal_t2i, {"prompt": prompt, "image_size": {"width": 2048, "height": 2048}, "output_format": "png", "enable_prompt_expansion": False, "num_images": 1}
    if spec.mode == "ideogram":
        return spec.fal_t2i, {"prompt": prompt, "image_size": "square_hd", "quality": "medium", "enable_prompt_expansion": False, "seed": seed, "num_images": 1}
    if spec.mode == "fibo":
        return spec.fal_t2i, {"prompt": prompt, "aspect_ratio": "1:1", "seed": seed}
    extra = {"num_inference_steps": 4} if spec.mode == "flux2" else {"enable_prompt_expansion": False}
    return spec.fal_t2i, {"prompt": prompt, "image_size": "square_hd", "output_format": "png", "seed": seed, "num_images": 1} | extra


def save_png(raw: bytes, out_png: Path) -> tuple[int, int]:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(raw)) as im:
        im.convert("RGB").save(out_png, "PNG")
        w, h = im.size
        return int(w), int(h)


def run_fal(spec: ModelSpec, prompt: str, refs: list[Path], out_png: Path, seed: int, fal_key: str) -> dict[str, object]:
    ep, payload = build_fal_payload(spec, prompt, refs, seed)
    if not ep:
        return {"status": "skipped", "note": "T2I-only on fal"}
    if not fal_key:
        return {"status": "error", "note": "FAL_API_KEY missing"}
    t0 = time.monotonic()
    req = urllib.request.Request(f"https://fal.run/{ep}", data=json.dumps(payload).encode(), headers={"Authorization": f"Key {fal_key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            data = json.loads(r.read().decode())
        imgs = data.get("images") or ([data["image"]] if isinstance(data.get("image"), dict) else [])
        url = imgs[0].get("url") if imgs and isinstance(imgs[0], dict) else None
        if not url:
            return {"status": "error", "note": "no image url in response", "sec": round(time.monotonic() - t0, 2)}
        if url.startswith("data:"):
            raw = base64.b64decode(url.split(",", 1)[1])
        else:
            with urllib.request.urlopen(url, timeout=120) as dr:
                raw = dr.read()
        w, h = save_png(raw, out_png)
        return {
            "status": "ok", "path": str(out_png), "w": w, "h": h,
            "sec": round(time.monotonic() - t0, 3), "endpoint": ep,
            "steps": payload.get("num_inference_steps"), "seed": data.get("seed"),
            "precision": data.get("precision"), "turbo": data.get("turbo"),
            "vgl": data.get("vgl") if spec.mode == "fibo" else None,
        }
    except urllib.error.HTTPError as e:
        return {"status": "error", "note": f"HTTP {e.code}: {e.read().decode('utf-8', 'ignore')[:120]}", "sec": round(time.monotonic() - t0, 2)}
    except Exception as e:
        return {"status": "error", "note": str(e)[:120], "sec": round(time.monotonic() - t0, 2)}


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _extract_cozy_error(stderr: str, stdout: str, fallback: str = "cozy run failed", max_len: int = 240) -> str:
    """Extract the real failure reason from `cozy run` output, filtering `next:` / `hint:` noise."""
    raw_lines: list[str] = []
    for stream in (stderr, stdout):
        if stream:
            raw_lines.extend(_ANSI_RE.sub("", line) for line in stream.splitlines())

    # JSON follow mode emits a terminal run.failed event, often with a long
    # request before the reason. Keep the run ID and reason, not the payload.
    for line in reversed(raw_lines):
        if not line.lstrip().startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        run = event.get("run", event)
        if not isinstance(run, dict):
            continue
        reason = run.get("reason") or event.get("error")
        if isinstance(reason, dict) and (reason.get("code") or reason.get("message")):
            parts = (run.get("id"), reason.get("code"), reason.get("message"))
            return " · ".join(str(value) for value in parts if value)[:max_len]

    # 1. Prefer explicit `error[...]` / `error:` lines (plus indented continuations and `cause:`).
    for idx, line in enumerate(raw_lines):
        stripped = line.strip()
        lower = stripped.lower()
        if lower.startswith("error[") or lower.startswith("error:"):
            parts = [stripped]
            for cont in raw_lines[idx + 1:]:
                cont_stripped = cont.strip()
                if not cont_stripped:
                    break
                cont_lower = cont_stripped.lower()
                if cont_lower.startswith(("next:", "hint:")):
                    break
                if cont.startswith((" ", "\t")) or cont_lower.startswith("cause:"):
                    parts.append(cont_stripped)
                else:
                    break
            return " ".join(parts)[:max_len]

    # 2. Otherwise filter out `next:` / `hint:` blocks and return the last meaningful line.
    meaningful: list[str] = []
    skip_indented = False
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            skip_indented = False
            continue
        lower = stripped.lower()
        if lower.startswith(("next:", "hint:")):
            skip_indented = True
            continue
        if skip_indented and line.startswith((" ", "\t")):
            continue
        skip_indented = False
        meaningful.append(stripped)

    if meaningful:
        return meaningful[-1][:max_len]
    non_empty = [line.strip() for line in raw_lines if line.strip()]
    return (non_empty[-1] if non_empty else fallback)[:max_len]


# These are Canvas recipes, not claims about private provider internals.
RECIPES = {
    "qwen-image-2": (40, False), "fibo-2": (50, False),
    "flux-2": (4, False), "flux.3-klein": (16, True),
    "ideogram-4-6": (12, False), "krea-2": (8, True),
    "minimax-h3-image": (6, True), "hunyuan-image-3": (50, False),
}


def cli(project: Path, *args: str, data=None) -> dict:
    process = subprocess.run(
        ["cozy", "--json", "--full", *args], cwd=project, text=True, capture_output=True,
        input=None if data is None else json.dumps(data),
    )
    if process.returncode:
        raise RuntimeError(_extract_cozy_error(process.stderr, process.stdout, args[0]))
    return json.loads(process.stdout.splitlines()[-1])


def require(ok: bool, message: str) -> None:
    if not ok:
        raise RuntimeError(message)


def receipt(project: Path, run_id: str, model: str, refs: list[Path], seed: int, machine: str,
            image_path: Path, out: Path, seconds: float) -> dict:
    import hashlib
    run = cli(project, "run", "show", run_id)
    require(run.get("status") == "completed" and run.get("machine") == machine,
            f"{run_id}: run failed or moved off {machine}")
    require(not (run.get("memo") or {}).get("memoized"), f"{run_id}: memoized sample")
    result = run["result"]
    meta = result["metadata"]
    roles = meta["ref_roles"]
    require(type(meta["bound_refs"]) is int and meta["bound_refs"] == len(roles) == len(refs),
            f"{run_id}: reference count {meta.get('bound_refs')} != {len(refs)}")
    sent = run["request"]["input"]["instructions"].get("references", [])
    expected_roles = [item.get("role", "reference") for item in sent]
    # Runtime moves a specific edit target to the front.
    if "edit" in expected_roles:
        expected_roles.insert(0, expected_roles.pop(expected_roles.index("edit")))
    require(roles == expected_roles and all(r in ("edit", "reference") for r in roles),
            f"{run_id}: runtime changed attachment roles")
    require(type(meta["steps"]) is int and meta["steps"] > 0 and type(meta["turbo"]) is bool,
            f"{run_id}: missing sampler settings")
    if model in RECIPES:
        steps, turbo = RECIPES[model]
        require(meta["steps"] == steps and meta["turbo"] is turbo, f"{run_id}: wrong recipe {meta}")
    require(result.get("seed") == seed, f"{run_id}: seed mismatch")
    require(run.get("execution_ms", 0) > 0 and seconds > 0, f"{run_id}: missing timing")
    w, h = save_png(image_path.read_bytes(), out)
    require(meta["resolution"] == f"{w}x{h}", f"{run_id}: export size disagrees with runtime")
    measurements = run.get("measurements", {})
    return {
        "status": "ok", "path": str(out), "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "w": w, "h": h, "sec": round(seconds, 3), "execution_ms": run["execution_ms"],
        "machine": machine, "run": run["id"], "seed": seed, "metadata": meta,
        "software": measurements.get("software"), "models": measurements.get("models"),
    }


def sampler_inputs(spec: ModelSpec, prompt: str, refs: list[Path], seed: int) -> dict:
    payload = {"instructions": prompt, "seed": seed, "megapixels": spec.mp}
    if not refs:
        payload["aspect_ratio"] = "1:1"
    if spec.turbo is not None:
        payload["turbo"] = spec.turbo
    return payload


def run_cozy(spec: ModelSpec, prompt: str, refs: list[Path], out_png: Path, seed: int,
             proj_dir: Path, machine: str) -> dict:
    """Direct public CLI arm. A successful export alone cannot prove that refs were used."""
    payload = sampler_inputs(spec, prompt, refs, seed)
    if refs:
        payload["references"] = [{"name": f"ref{i}", "image": str(p.resolve())}
                                 for i, p in enumerate(refs, 1)]
    with tempfile.TemporaryDirectory(prefix="cozy-out-", dir=proj_dir) as exp:
        path = Path(exp) / "req.json"
        path.write_text(json.dumps(payload))
        start = time.monotonic()
        final = cli(proj_dir, "run", spec.cozy, "--on", machine, "--input", str(path), "-o", exp)
        wall = time.monotonic() - start
        run = final.get("run", final)
        images = [p for p in Path(exp).iterdir() if p.suffix.lower() in (".webp", ".jpg", ".jpeg", ".png")]
        require(len(images) == 1, f"{spec.cozy}: expected one exported image")
        return receipt(proj_dir, run["id"], spec.cozy.split("/")[0], refs, seed, machine,
                       images[0], out_png, wall)


def open_asset(page, name: str) -> None:
    board = page.get_by_role("region", name="Project canvas")
    page.locator(f'[role="option"][data-asset="{name}"]').wait_for(state="attached")
    board.focus()
    target = page.locator(f'[role="option"][data-asset="{name}"][aria-selected="true"]')
    # Back to canvas keeps the previous selection. Search in both directions.
    for direction in ("ArrowRight", "ArrowLeft"):
        for _ in range(board.get_by_role("option").count() + 1):
            if target.count():
                board.press("Enter")
                page.locator(f'[data-focused-asset="{name}"]').wait_for()
                return
            board.press(direction)
            page.wait_for_timeout(200)
    raise RuntimeError(f"Cannot focus {name} on Canvas")


def rewrite_prompt(page, project: Path, spec: ModelSpec, prompt: str, refs: list[Path],
                   seed: int, shot: Path, native: bool = False) -> dict:
    """Use the same project, asset, rewriter picker and Rewrite button as a Canvas user."""
    import hashlib
    nodes = {f"ref{i}": {"kind": "image", "takes": [{"file": str(p.resolve())}]}
             for i, p in enumerate(refs, 1)}
    name = "candidate"
    nodes[name] = {spec.cozy: sampler_inputs(spec, prompt, refs, seed)}
    require(cli(project, "apply", "-f", "-", data=nodes)["applied"], "could not create Canvas inputs")
    ctx = cli(project, "get", name, "--prompt-context", "instructions", "--prompt-source", "original")
    digests = ["sha256:" + hashlib.sha256(p.read_bytes()).hexdigest() for p in refs]
    require(ctx["image_digests"] == digests, "wrong rewrite input photos or order")
    page.goto(cli(project, "open")["url"], wait_until="domcontentloaded")
    open_asset(page, name)
    if native:
        page.get_by_role("button", name="Overrides", exact=True).click()
        page.locator('[data-model-slot="__rewriter"]').click()
        group = page.get_by_role("radiogroup", name="Prompt Rewriter")
        group.get_by_role("radio", name=re.compile("Fibo", re.I)).click()
        page.keyboard.press("Escape")
    started = time.monotonic()
    with page.expect_response(lambda response: response.url.endswith("/rewrite"), timeout=0) as pending:
        page.get_by_role("button", name="Rewrite Instructions", exact=True).click()
    response = pending.value
    require(response.ok, f"Rewrite HTTP {response.status}")
    # A browser can discard the SSE response body. Inspect the persisted Enhanced entry
    # and the actual VLM run that supplied it, just as the consumer sees them.
    request = response.request.post_data_json
    require(request.get("asset") == name and request["prompt"] == prompt, "wrong rewrite request")
    model_key = ctx["model_key"]
    while True:
        page.wait_for_timeout(500)
        runs = cli(project, "run", "ls")["runs"]
        if runs and runs[0]["status"] in ("failed", "canceled"):
            raise RuntimeError(f"VLM {runs[0]['id']} {runs[0]['status']}")
        saved = cli(project, "get", name)["nodes"][name]
        entry = (saved.get("enhanced") or {}).get(model_key, {})
        if entry.get("prompt") and runs and runs[0]["status"] == "completed":
            break
        if not page.get_by_role("button", name=re.compile("Stop")).count() and time.monotonic() - started > 5:
            # A finished job may need another board save tick. Active work is never
            # rejected on elapsed time alone.
            if not runs or runs[0]["status"] == "completed":
                raise RuntimeError("Rewrite stopped without persisting the enhanced prompt")
    run = runs[0]
    if native:
        require(saved.get("rewriter") == "native" or request.get("rewriter") == "native",
                "native rewriter was not selected")
    else:
        require("qwen4/ask" in run["target"], f"expected Qwen-4, received {run['target']}")
    actual = cli(project, "run", "show", run["id"])["request"]["input"]
    require(actual.get("images", []) == digests, "VLM received different source images")
    rewritten = entry["prompt"]
    require(rewritten.strip() and rewritten != prompt, "empty or unchanged rewrite")
    if spec.mode == "fibo" or rewritten.lstrip().startswith("{"):
        require(isinstance(json.loads(rewritten), dict), "invalid structured rewrite")
    if spec.mode == "fibo" and refs:
        require(bool(json.loads(rewritten).get("edit_instruction")), "missing Fibo edit instruction")
    done = {**entry, "model_key": model_key, "profile": ctx["profile"], "vlm_prompt": actual.get("prompt"),
            "rewriter": "native" if native else "default", "run": run["id"],
            "machine": run["machine"], "target": run["target"],
            "sec": round(time.monotonic() - started, 3), "image_digests": digests}
    require(saved[spec.cozy]["instructions"] == prompt, "Original prompt was overwritten")
    planned = cli(project, "plan", name)["targets"][0]
    require([item["files"]["image"] for item in planned["inputs"]] == digests,
            "render plan lost or reordered photos")
    page.screenshot(path=str(shot))
    return done


def render_enhanced(project: Path, model: str, refs: list[Path], seed: int, machine: str, out: Path) -> dict:
    start = time.monotonic()
    final = cli(project, "render", "candidate", "--on", machine)
    wall = time.monotonic() - start
    take, = final["takes"]
    require(take["state"] == "done" and take["name"] == "candidate", "missing Canvas take")
    return receipt(project, str(take["run"]), model, refs, seed, machine, Path(take["file"]), out, wall)


def compare_settings(cozy: dict, fal: dict) -> dict:
    """Fail on declared mismatches. Undisclosed hosted settings cannot establish parity."""
    axes = ("turbo", "steps", "precision")
    unknown = []
    for field in axes:
        actual, expected = cozy["metadata"].get(field), fal.get(field)
        if expected is None or actual is None:
            unknown.append(field)
        else:
            require(actual == expected, f"unmatched {field}: {actual} vs {expected}")
    if (fal["w"], fal["h"]) != (cozy["w"], cozy["h"]):
        unknown.append("different output sizes")
    return {"matched": not unknown, "unverified": unknown}


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    p = Path("/usr/share/fonts/truetype/dejavu") / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    return ImageFont.truetype(str(p), size) if p.is_file() else ImageFont.load_default()


def fit_tile(im: Image.Image, size: int) -> Image.Image:
    c, copy = Image.new("RGB", (size, size), (24, 24, 28)), im.convert("RGB")
    copy.thumbnail((size, size), Image.Resampling.LANCZOS)
    c.paste(copy, ((size - copy.width) // 2, (size - copy.height) // 2))
    return c


def refs_tile(refs: list[Path], size: int, font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> Image.Image:
    c = Image.new("RGB", (size, size), (24, 24, 28))
    if not refs:
        ImageDraw.Draw(c).text((16, size // 2 - 10), "Text-to-Image (no ref)", fill=(150, 155, 165), font=font)
        return c
    if len(refs) == 1:
        with Image.open(refs[0]) as im:
            return fit_tile(im, size)
    cw, ch = size // 2, size // ((len(refs) + 1) // 2)
    for i, p in enumerate(refs[:4]):
        with Image.open(p) as im:
            sub = im.convert("RGB")
            sub.thumbnail((cw - 6, ch - 6), Image.Resampling.LANCZOS)
            c.paste(sub, ((i % 2) * cw + (cw - sub.width) // 2, (i // 2) * ch + (ch - sub.height) // 2))
    return c


def result_tile(res: dict[str, object], size: int, font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> Image.Image:
    path_val = res.get("path")
    if res.get("status") == "ok" and isinstance(path_val, str) and Path(path_val).is_file():
        with Image.open(path_val) as im:
            return fit_tile(im, size)
    status_val = res.get("status")
    status_str = status_val if isinstance(status_val, str) else "none"
    note_val = res.get("note")
    note_str = note_val if isinstance(note_val, str) else ""
    err = status_str == "error"
    c = Image.new("RGB", (size, size), (48, 24, 28) if err else (32, 34, 40))
    msg = f"[{status_str.upper()}]\n" + textwrap.fill(note_str, width=36)
    ImageDraw.Draw(c).multiline_text((16, 20), msg, fill=(255, 160, 160) if err else (165, 170, 180), font=font, spacing=4)
    return c


def render_contact_sheet(model: str, rows: list[ParityRow], out_path: Path, machine: str, seed: int) -> None:
    tile, pad, hdr, sub = 512, 16, 62, 34
    w, h = pad * 4 + tile * 3, hdr + pad + len(rows) * (sub + tile + pad)
    sheet = Image.new("RGB", (w, h), (16, 17, 20))
    draw = ImageDraw.Draw(sheet)
    f_t, f_s, f_b = load_font(21, True), load_font(15, True), load_font(14)
    draw.rectangle([0, 0, w, hdr], fill=(26, 28, 34))
    draw.text((pad, 18), f"Visual comparison — {model}  |  {machine}  requested seed {seed}  |  see summary for setting differences  {time.strftime('%Y-%m-%d %H:%M')}", fill=(242, 245, 250), font=f_t)
    for i, r in enumerate(rows):
        y, c, f = hdr + pad + i * (sub + tile + pad), r["cozy"], r["fal"]
        lbls = [
            f"{r['name']} — Ref(s)",
            f"Cozy Strassen ({c['w']}x{c['h']}, {c['sec']}s)" if c.get("status") == "ok" else f"Cozy Strassen ({c.get('status')})",
            f"fal.ai ({f['w']}x{f['h']}, {f['sec']}s)" if f.get("status") == "ok" else f"fal.ai ({f.get('status')})",
        ]
        for col, (lbl, im) in enumerate(zip(lbls, [refs_tile(r["refs"], tile, f_b), result_tile(c, tile, f_b), result_tile(f, tile, f_b)])):
            x = pad + col * (tile + pad)
            draw.rectangle([x, y, x + tile, y + sub], fill=(34, 37, 45))
            draw.text((x + 10, y + 8), lbl, fill=(230, 234, 242), font=f_s)
            sheet.paste(im, (x, y + sub))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, "PNG")


def main() -> int:
    from contextlib import ExitStack

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, help="Comma-separated model names")
    parser.add_argument("--on", help="One named machine for all Cozy runs, including the VLM")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prompts", default=",".join(PROMPTS))
    parser.add_argument("--refs-dir", type=Path, default=default_refs_dir())
    parser.add_argument("--same-subject-refs", default="")
    parser.add_argument("--seed", type=int, default=42)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fal-only", action="store_true")
    mode.add_argument("--cozy-only", action="store_true")
    parser.add_argument("--rewrite", action="store_true", help="Add a real Canvas Qwen-4 arm")
    parser.add_argument("--native", action="store_true", help="Add the Fibo native rewriter arm")
    parser.add_argument("--require-matched", action="store_true",
                        help="Refuse comparison if the provider hides settings or sizes differ")
    args = parser.parse_args()
    if not args.fal_only and (not args.on or args.on in ("any", "new") or "," in args.on):
        parser.error("choose one machine with --on")
    if args.fal_only and (args.rewrite or args.native):
        parser.error("rewriting needs the Cozy arm")
    if args.require_matched and (args.fal_only or args.cozy_only):
        parser.error("matching needs both arms")
    models = [m.strip() for m in args.models.split(",")]
    keys = [k.strip() for k in args.prompts.split(",")]
    if set(models) - MODELS.keys() or set(keys) - PROMPTS.keys():
        parser.error("unknown model or prompt")
    if not args.cozy_only:
        for model in models:
            if not MODELS[model].fal_t2i and not MODELS[model].fal_edit:
                parser.error(f"{model} has no active fal endpoint. Run this model separately with --cozy-only.")
    fal_key = "" if args.cozy_only else load_fal_key()
    require(args.cozy_only or bool(fal_key), "fal key missing")
    with ExitStack() as stack:
        browser = None
        if args.rewrite or args.native:
            from playwright.sync_api import sync_playwright
            pw = stack.enter_context(sync_playwright())
            browser = pw.chromium.launch(executable_path=shutil.which("google-chrome"))
            stack.callback(browser.close)
        for model in models:
            spec = MODELS[model]
            folder = args.out.resolve() / model
            folder.mkdir(parents=True, exist_ok=True)
            summary = folder / "summary.json"
            require(not summary.exists(), f"{summary} exists, use a fresh output directory")
            rows = []
            warmed = set()
            for key in keys:
                filenames, edit, template = PROMPTS[key]
                refs = [(args.refs_dir / path).resolve() for path in filenames]
                if key == "same_subject" and args.same_subject_refs:
                    refs = [Path(f.strip()).resolve() for f in args.same_subject_refs.split(",")]
                if refs and not spec.fal_edit and not args.cozy_only:
                    continue
                require(all(p.is_file() for p in refs), f"missing image for {key}")
                raw = format_cozy_prompt(template, len(refs), edit)
                fp = cozy_to_fal_tags(raw, len(refs), spec.ref_style)
                row = {"name": key, "refs": refs, "cozy_prompt": raw, "fal_prompt": fp}
                if not args.fal_only:
                    print(model, key, "raw", flush=True)
                    with tempfile.TemporaryDirectory(prefix="cozy-oracle-", dir="/tmp") as tmp:
                        project = Path(tmp)
                        cli(project, "new", ".", "--unencrypted", "--no-open", "--yes")
                        if "raw" not in warmed:
                            warm = run_cozy(spec, raw, refs, project / "warm.png", args.seed + 1, project, args.on)
                            warmed.add("raw")
                        row["cozy"] = run_cozy(spec, raw, refs, folder / f"{key}_cozy.png", args.seed, project, args.on)
                        row["cozy"].update(warmup=True, warmup_run=warm["run"])
                if not args.cozy_only:
                    endpoint = spec.fal_edit if refs else spec.fal_t2i
                    if endpoint not in warmed:
                        first = run_fal(spec, fp, refs, folder / f"{key}_warm_fal.png", args.seed + 1, fal_key)
                        require(first["status"] == "ok", f"{endpoint} warmup failed: {first.get('note')}")
                        warmed.add(endpoint)
                    hosted = run_fal(spec, fp, refs, folder / f"{key}_fal.png", args.seed, fal_key)
                    require(hosted["status"] == "ok", f"{endpoint}: {hosted.get('note')}")
                    hosted["warmup"] = True
                    row["fal"] = hosted
                    if "cozy" in row:
                        match = compare_settings(row["cozy"], hosted)
                        require(not args.require_matched or match["matched"], f"unverified oracle: {match}")
                        row["comparison"] = match
                if "cozy" in row:
                    required = ["edit"] if edit else ["reference"] * len(refs)
                    require(row["cozy"]["metadata"]["ref_roles"] == required, f"{model}/{key}: wrong roles")
                rows.append(row)
            require(bool(rows), f"no applicable cases for {model}")
            raw_rows = list(rows)
            for native in (False, True):
                if not (args.native and model == "fibo-2" if native else args.rewrite):
                    continue
                # Batch rewrites first, then warm the renderer again after the VLM.
                with ExitStack() as projects:
                    jobs = []
                    for row in raw_rows:
                        label = row["name"] + ("_native" if native else "_rewritten")
                        print(model, label, "Canvas", flush=True)
                        project = Path(projects.enter_context(tempfile.TemporaryDirectory(prefix="cozy-oracle-", dir="/tmp")))
                        cli(project, "new", ".", "--unencrypted", "--no-open", "--yes")
                        cli(project, "machine", "use", args.on)
                        page = browser.new_page(viewport={"width": 1440, "height": 960})
                        try:
                            event = rewrite_prompt(page, project, spec, row["cozy_prompt"], row["refs"],
                                                   args.seed, folder / f"{label}_canvas.png", native)
                        finally:
                            page.close()
                        require(event["machine"] == args.on, "wrong rewrite machine")
                        jobs.append((project, row, label, event))
                    first = jobs[0][0]
                    # Different seed prevents a memo hit on the measured render.
                    warm = run_cozy(spec, "A clean studio photograph of an orange.", [],
                             first / "rewarm.png", args.seed + 2 + int(native), first, args.on)
                    for project, row, label, event in jobs:
                        print(model, label, "render", flush=True)
                        result = render_enhanced(project, model, row["refs"], args.seed, args.on, folder / f"{label}_cozy.png")
                        require(result["metadata"]["ref_roles"] == row["cozy"]["metadata"]["ref_roles"],
                                f"{model}/{label}: rewrite changed roles")
                        result.update(warmup=True, warmup_run=warm["run"])
                        rows.append({"name": label, "refs": row["refs"], "cozy": result, "rewrite": event,
                                     "cozy_prompt": event["prompt"], "original": row["cozy_prompt"]})
            if not args.fal_only and not args.cozy_only:
                render_contact_sheet(model, raw_rows, folder / "contact_sheet.png", args.on, args.seed)
            summary.write_text(json.dumps(rows, indent=2, default=str))
            print(f"{summary} · {len(rows)} rows to review", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

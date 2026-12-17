#!/usr/bin/env python3
"""Visual parity runner: Cozy Strassen (`cozy run`) vs fal.ai Oracle side-by-side contact sheets."""
from __future__ import annotations

import argparse, base64, io, json, mimetypes, os, re, shutil, subprocess, sys, tempfile, textwrap, time, urllib.error, urllib.request
from concurrent.futures import Future, ThreadPoolExecutor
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
    fal_t2i: str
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
    "hunyuan-image-3": ModelSpec("hunyuan-image-3/image", "fal-ai/hunyuan-image/v3/instruct/text-to-image", "fal-ai/hunyuan-image/v3/instruct/edit", "natural", "standard", False, 1),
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


def _extract_ask_texts(obj: object) -> list[str]:
    if not isinstance(obj, dict):
        return []
    candidates: list[object] = [obj.get("texts")]
    for key in ("result", "outputs"):
        sub = obj.get(key)
        if isinstance(sub, dict):
            candidates.append(sub.get("texts"))
    run_obj = obj.get("run")
    if isinstance(run_obj, dict):
        run_res = run_obj.get("result")
        if isinstance(run_res, dict):
            candidates.append(run_res.get("texts"))
    for cand in candidates:
        if isinstance(cand, list):
            strs = [item.strip() for item in cand if isinstance(item, str) and item.strip()]
            if strs:
                return strs
    return []


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _extract_cozy_error(stderr: str, stdout: str, fallback: str = "cozy run failed", max_len: int = 240) -> str:
    """Extract the real failure reason from `cozy run` output, filtering `next:` / `hint:` noise."""
    raw_lines: list[str] = []
    for stream in (stderr, stdout):
        if stream:
            raw_lines.extend(_ANSI_RE.sub("", line) for line in stream.splitlines())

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


def rewrite_prompt(prompt: str, refs: list[Path], model: str, spec: ModelSpec, proj_dir: Path, proj_id: str | None, machine: str, calcifer_url: str) -> str:
    if calcifer_url and proj_id and not refs:
        try:
            body = json.dumps({"tool": spec.cozy, "field": "instructions", "prompt": prompt}).encode()
            req = urllib.request.Request(f"{calcifer_url.rstrip('/')}/v1/projects/{proj_id}/rewrite", data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=90) as r:
                for line in r.read().decode("utf-8", "ignore").splitlines():
                    if line.startswith("data:") and '"prompt"' in line:
                        parsed = json.loads(line[5:])
                        rewritten = parsed.get("prompt") if isinstance(parsed, dict) else None
                        if isinstance(rewritten, str) and rewritten.strip():
                            return rewritten.strip()
        except Exception as e:
            print(f"[rewrite] Calcifer rewrite failed ({e}); falling back to qwen4/ask", file=sys.stderr)
    req_path = proj_dir / f"rw_{time.monotonic_ns()}.json"
    sys_msg = f"Rewrite into one concrete production prompt for {model}. Keep every constraint, exact quoted text, and <refN>/<edit:refN> token verbatim. Output ONLY the prompt."
    req_path.write_text(json.dumps({"system": sys_msg, "prompt": prompt, "images": [str(p.resolve()) for p in refs], "temperature": 0, "max_tokens": 768}), encoding="utf-8")
    try:
        proc = subprocess.run(["cozy", "run", "qwen4/ask", "--on", machine, "--input", str(req_path), "--json"], cwd=proj_dir, capture_output=True, text=True, timeout=240)
        for line in reversed(proc.stdout.splitlines()):
            if '"texts"' in line:
                texts = _extract_ask_texts(json.loads(line))
                if texts:
                    return texts[0]
        if proc.returncode != 0:
            err = _extract_cozy_error(proc.stderr, proc.stdout, "qwen4/ask failed", max_len=200)
            print(f"[rewrite] qwen4/ask exited {proc.returncode}: {err}; using raw prompt", file=sys.stderr)
        else:
            print("[rewrite] qwen4/ask returned no texts in JSON output; using raw prompt", file=sys.stderr)
    except Exception as e:
        print(f"[rewrite] qwen4/ask exception ({e}); using raw prompt", file=sys.stderr)
    finally:
        req_path.unlink(missing_ok=True)
    return prompt


def run_cozy(spec: ModelSpec, prompt: str, refs: list[Path], out_png: Path, seed: int, proj_dir: Path, machine: str) -> dict[str, object]:
    t0 = time.monotonic()
    exp_dir = Path(tempfile.mkdtemp(prefix="cozy-out-", dir=proj_dir))
    payload: dict[str, object] = {"instructions": prompt, "seed": seed, "megapixels": spec.mp}
    if refs:
        payload["references"] = [{"name": f"ref{i}", "image": str(p.resolve())} for i, p in enumerate(refs, 1)]
    else:
        payload["aspect_ratio"] = "1:1"
    if spec.turbo is not None:
        payload["turbo"] = spec.turbo
    (exp_dir / "req.json").write_text(json.dumps(payload), encoding="utf-8")
    try:
        proc = subprocess.run(["cozy", "run", spec.cozy, "--on", machine, "--input", str(exp_dir / "req.json"), "-o", str(exp_dir)], cwd=proj_dir, capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            err = _extract_cozy_error(proc.stderr, proc.stdout, "cozy run failed", max_len=240)
            return {"status": "error", "note": err, "sec": round(time.monotonic() - t0, 2)}
        imgs = sorted(p for p in exp_dir.iterdir() if p.suffix.lower() in {".png", ".webp", ".jpg", ".jpeg"})
        if not imgs:
            return {"status": "error", "note": "no image exported", "sec": round(time.monotonic() - t0, 2)}
        w, h = save_png(imgs[0].read_bytes(), out_png)
        return {"status": "ok", "path": str(out_png), "w": w, "h": h, "sec": round(time.monotonic() - t0, 2)}
    except Exception as e:
        return {"status": "error", "note": str(e)[:120], "sec": round(time.monotonic() - t0, 2)}
    finally:
        shutil.rmtree(exp_dir, ignore_errors=True)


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
    draw.text((pad, 18), f"Oracle Visual Parity — {model}  |  on={machine}  seed={seed}  {time.strftime('%Y-%m-%d %H:%M')}", fill=(242, 245, 250), font=f_t)
    for i, r in enumerate(rows):
        y, c, f = hdr + pad + i * (sub + tile + pad), r["cozy"], r["fal"]
        lbls = [
            f"{r['name']} — Ref(s)",
            f"Cozy Strassen ({c['w']}x{c['h']}, {c['sec']}s)" if c.get("status") == "ok" else f"Cozy Strassen ({c.get('status')})",
            f"fal.ai Oracle ({f['w']}x{f['h']}, {f['sec']}s)" if f.get("status") == "ok" else f"fal.ai Oracle ({f.get('status')})",
        ]
        for col, (lbl, im) in enumerate(zip(lbls, [refs_tile(r["refs"], tile, f_b), result_tile(c, tile, f_b), result_tile(f, tile, f_b)])):
            x = pad + col * (tile + pad)
            draw.rectangle([x, y, x + tile, y + sub], fill=(34, 37, 45))
            draw.text((x + 10, y + 8), lbl, fill=(230, 234, 242), font=f_s)
            sheet.paste(im, (x, y + sub))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, "PNG")


def main() -> int:
    p = argparse.ArgumentParser(description="Side-by-side Cozy Strassen vs fal.ai visual parity runner.")
    p.add_argument("--models", required=True, help=f"Comma-separated models ({','.join(MODELS)})")
    p.add_argument("--on", default="any", help="Cozy machine target for `cozy run --on` (default: any)")
    p.add_argument("--out", required=True, type=Path, help="Output directory for PNGs, summaries, and contact sheets")
    p.add_argument("--prompts", default="t2i,poster,edit,multi_char,same_subject", help="Comma-separated prompt keys")
    p.add_argument("--refs-dir", type=Path, default=default_refs_dir(), help="Benchmark reference images directory")
    p.add_argument("--same-subject-refs", default="", help="Comma-separated custom ref paths for same_subject")
    p.add_argument("--seed", type=int, default=42, help="Seed for Cozy and fal.ai (default: 42)")
    p.add_argument("--fal-only", action="store_true", help="Run fal.ai oracle only")
    p.add_argument("--cozy-only", action="store_true", help="Run Cozy only")
    p.add_argument("--rewrite", action="store_true", help="Rewrite prompts via Calcifer or qwen4/ask (keeps raw + rewritten edit)")
    p.add_argument("--calcifer-url", default=os.environ.get("CALCIFER_URL", ""), help="Optional Calcifer URL for --rewrite")
    args = p.parse_args()
    if args.fal_only and args.cozy_only:
        sys.exit("error: --fal-only and --cozy-only are mutually exclusive")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    pkeys = [k.strip() for k in args.prompts.split(",") if k.strip()]
    for m in models:
        if m not in MODELS:
            sys.exit(f"error: unknown model {m!r}; expected one of {', '.join(MODELS)}")
    for k in pkeys:
        if k not in PROMPTS:
            sys.exit(f"error: unknown prompt {k!r}; expected one of {', '.join(PROMPTS)}")

    fal_key = "" if args.cozy_only else load_fal_key()
    scratch, proj_id = None, None
    if not args.fal_only or args.rewrite:
        scratch = Path(tempfile.mkdtemp(prefix="cozy-oracle-parity-"))
        init = subprocess.run(["cozy", "new", "--unencrypted", "--no-open", "--yes", "--json", str(scratch)], capture_output=True, text=True)
        if init.returncode != 0:
            shutil.rmtree(scratch, ignore_errors=True)
            sys.exit(f"error: scratch project creation failed: {init.stderr.strip()}")
        for line in init.stdout.splitlines():
            try:
                proj_id = json.loads(line).get("id") or proj_id
            except json.JSONDecodeError:
                pass
    try:
        custom_ss = [Path(s.strip()) for s in args.same_subject_refs.split(",") if s.strip()]
        for model in models:
            spec, mdir = MODELS[model], args.out / model
            jobs: list[JobSpec] = []
            mdir.mkdir(parents=True, exist_ok=True)
            for key in pkeys:
                ref_names, edit_role, tmpl = PROMPTS[key]
                refs = custom_ss if (key == "same_subject" and custom_ss) else [args.refs_dir / r for r in ref_names]
                if missing := [str(r) for r in refs if not r.is_file()]:
                    sys.exit(f"error: missing ref(s) for {key}: {', '.join(missing)}")
                variants = [(key, False), (f"{key}_rewritten", True)] if (args.rewrite and key == "edit") else [(key, args.rewrite)]
                for name, do_rw in variants:
                    cp = format_cozy_prompt(tmpl, len(refs), edit_role)
                    if do_rw and scratch:
                        cp = rewrite_prompt(cp, refs, model, spec, scratch, proj_id, args.on, args.calcifer_url)
                    fp = cozy_to_fal_tags(cp, len(refs), spec.ref_style) if refs else cp
                    jobs.append({"name": name, "refs": refs, "cozy_prompt": cp, "fal_prompt": fp})
            with ThreadPoolExecutor(max_workers=min(5, max(1, len(jobs)))) as pool:
                futs: dict[str, Future[dict[str, object]] | None] = {
                    j["name"]: (
                        pool.submit(run_fal, spec, j["fal_prompt"], j["refs"], mdir / f"{j['name']}_fal.png", args.seed, fal_key)
                        if not args.cozy_only
                        else None
                    )
                    for j in jobs
                }
                rows: list[ParityRow] = []
                for j in jobs:
                    fut = futs[j["name"]]
                    cozy_res: dict[str, object] = (
                        {"status": "skipped", "note": "--fal-only"}
                        if (args.fal_only or not scratch)
                        else run_cozy(spec, j["cozy_prompt"], j["refs"], mdir / f"{j['name']}_cozy.png", args.seed, scratch, args.on)
                    )
                    fal_res: dict[str, object] = fut.result() if fut is not None else {"status": "skipped", "note": "--cozy-only"}
                    rows.append({**j, "cozy": cozy_res, "fal": fal_res})
            sheet = mdir / "contact_sheet.png"
            render_contact_sheet(model, rows, sheet, args.on, args.seed)
            (mdir / "summary.json").write_text(json.dumps([{**r, "refs": [str(p) for p in r["refs"]]} for r in rows], indent=2), encoding="utf-8")
            print(f"[{model}] contact sheet -> {sheet}")
    finally:
        if scratch:
            shutil.rmtree(scratch, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

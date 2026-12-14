"""Stock Blender guide pilot for an isolated worker. Only process trusted local files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERSION = "Blender 4.5.17"
TOTAL = {"flat": 360, "orbit": 360, "minute": 1440}


def digest(p: Path) -> str:
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inclusive(first: int, start: int, end: int) -> tuple[int, int]:
    """Map zero-based half-open editorial frames to Blender's inclusive endpoints."""
    if not (first >= 1 and 0 <= start < end):
        raise ValueError("expected start >= 0 and exclusive end > start")
    return first + start, first + end - 1


def run(cmd: list[str], cwd: Path, seconds: int = 300) -> str:
    # Never pass the account's normal configuration or API tokens through to Blender.
    env = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH") if k in os.environ}
    env.update(HOME=str(cwd), TMPDIR=str(cwd), PYTHONDONTWRITEBYTECODE="1")
    child = subprocess.run(
        cmd,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        timeout=seconds,
    )
    if child.returncode:
        raise ValueError(f"{Path(cmd[0]).name} exited {child.returncode}\n{child.stdout[-1800:]}")
    return child.stdout


def encode(start: int, end: int, job: Path, preset: str) -> None:
    first, last = inclusive(1, start, end)
    count = last - first + 1
    out = job / "guide.mp4"
    frames = job / "frames"
    if sorted(p.name for p in frames.glob("*.png")) != [f"{n:04d}.png" for n in range(first, last + 1)]:
        raise ValueError("missing or extra source frames")
    run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-n",
            "-framerate",
            "24",
            "-start_number",
            str(first),
            "-i",
            "frames/%04d.png",
            "-an",
            "-vf",
            "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
            "-colorspace",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_primaries",
            "bt709",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "12" if preset == "flat" else "13",
            "-movflags",
            "+faststart",
            str(out),
        ],
        job,
    )
    probe = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,width,height,avg_frame_rate,nb_read_frames,duration,start_time",
            "-of",
            "json",
            str(out),
        ],
        job,
    )
    (stream,) = json.loads(probe)["streams"]
    if (
        stream["codec_name"],
        stream["width"],
        stream["height"],
        stream["avg_frame_rate"],
        int(stream["nb_read_frames"]),
    ) != ("h264", 672, 384, "24/1", count) or (
        abs(float(stream["duration"]) - count / 24) > 1e-6 or float(stream["start_time"]) != 0
    ):
        raise ValueError(f"invalid guide output: {stream}")
    (job / "probe.json").write_text(probe)
    for i in sorted({first, (first + last) // 2, last}):
        shutil.copyfile(frames / f"{i:04d}.png", job / f"key-{i - 1}.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("author", "inspect", "plan", "revise", "render", "export", "standin")
    )
    parser.add_argument("--preset", choices=tuple(TOTAL), default="flat")
    parser.add_argument("--view", choices=("A", "B"), help="orbit preview camera (A follows, B watches)")
    parser.add_argument("out", type=Path, help="new results directory")
    parser.add_argument("--source", type=Path, help="trusted Salt Flat .blend file")
    parser.add_argument("--expected-sha256", help="required on revision, from plan receipt")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    args = parser.parse_args()
    action = str(args.action)
    preset = str(args.preset)
    total = TOTAL[preset]
    if args.end is None:
        args.end = total
    if args.view and (preset != "orbit" or action != "render"):
        parser.error("--view applies only to render --preset orbit")
    if action in ("plan", "revise") and preset != "flat":
        parser.error("the six-frame landing revision targets the flat preset")
    if action in ("export", "standin") and preset == "flat":
        parser.error(f"{action} requires orbit or minute")
    out = Path(args.out).resolve()
    if args.out.is_symlink() or out.exists():
        parser.error("each invocation needs a fresh directory")
    if (args.source is None) != (action == "author"):
        parser.error("only author creates a scene without a source")
    if not 0 <= args.start < args.end <= total or (
        action != "render" and (args.start, args.end) != (0, total)
    ):
        parser.error(f"only render accepts a range, within [0,{total})")
    if action == "revise" and not args.expected_sha256:
        parser.error("revise requires the scene digest from plan")
    blender = shutil.which(os.environ.get("BLENDER", "blender"))
    if not blender:
        parser.error("set BLENDER to the Blender 4.5.17 executable")
    blender = str(Path(blender).resolve())
    start = time.monotonic()
    result: dict[str, object] = {"action": action, "preset": preset}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".blocking-") as d:
        job = Path(d)
        version = run([blender, "--version"], job).splitlines()[0]
        if version != VERSION + " LTS":
            raise ValueError(f"expected {VERSION} LTS, found {version}")
        result["blender"] = version
        cmd = [
            blender,
            "-b",
            "--factory-startup",
            "--disable-autoexec",
            "--offline-mode",
            "--python-exit-code",
            "1",
        ]
        if args.source:
            source = Path(args.source)
            if source.is_symlink() or not source.is_file() or source.stat().st_size > 64 * 1024 * 1024:
                raise ValueError("a regular, trusted Salt Flat scene up to 64 MiB is required")
            frozen = job / "input.blend"
            shutil.copyfile(source, frozen)
            identity = digest(frozen)
            result["source_sha256"] = identity
            if args.expected_sha256 and identity != args.expected_sha256:
                raise ValueError("source changed since plan")
            cmd += [
                str(frozen),
                "-P",
                str(HERE / "adapter.py"),
                "--",
                action,
                preset,
                args.view or "A",
                "6" if action in ("plan", "revise") else str(args.start),
                str(args.end),
            ]
        else:
            script = "scene" if preset == "flat" else preset
            cmd += ["-P", str(HERE / f"{script}.py"), "--"]
            if preset == "flat":
                cmd.append(str(HERE / "shot.json"))
            cmd.append("guide.blend")
        run(cmd, job, seconds=1200 if preset == "minute" else 300)
        if action == "render":
            result.update(
                range=[args.start, args.end],
                blender_frames=inclusive(1, args.start, args.end),
                engine="CYCLES",
                device="CPU",
            )
            if preset == "orbit":
                result["view"] = args.view or "A"
            encode(args.start, args.end, job, preset)
        if action in ("plan", "revise"):
            result["changes"] = json.loads((job / "changes.json").read_text())
        names = {
            "author": ["guide.blend"],
            "standin": ["guide.blend"],
            "export": ["guide.glb", "motion.json"],
            "inspect": ["motion.json"],
            "plan": ["changes.json"],
            "revise": ["changes.json", "guide.blend"],
            "render": [
                "guide.mp4",
                "probe.json",
                "motion.json",
                *(p.name for p in sorted(job.glob("key-*.png"))),
            ],
        }
        # A missing, empty or linked result can never count as a successful operation.
        files = [job / name for name in names[action]]
        if any(p.is_symlink() or not p.is_file() or not p.stat().st_size for p in files):
            raise ValueError("invalid job outputs")
        result.update(elapsed_s=round(time.monotonic() - start, 3), sha256={p.name: digest(p) for p in files})
        out.mkdir(mode=0o700)
        for path in files:
            path.rename(out / path.name)
        (out / "receipt.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(f"Blender pilot: {exc}") from exc

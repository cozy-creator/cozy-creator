#!/usr/bin/env bash
# End-to-end verification of durable render handles and unambiguous replay.
# Runs on a disposable default home. Set RESTART_RENDER_CHECK=1 only when
# this test owns the controller; shared shards must not interrupt other tests.
set -euo pipefail
: "${COZY:?path to the candidate binary}"
work=$(mktemp -d "${1:?scratch directory}/actions.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
ffmpeg -nostdin -loglevel error -f lavfi -i testsrc2=s=320x180:r=24:d=2 -threads 2 -c:v libx264 "$work/clip.mp4"
python3 - "$COZY" "$work" <<'PY'
import json
import os
import subprocess
import sys
from pathlib import Path

exe, work = str(Path(sys.argv[1]).resolve()), Path(sys.argv[2])
project = work / "cut"


def cli(*args, data=None, status=0):
    r = subprocess.run(
        [exe, "--json", *args],
        cwd=project if project.exists() else work,
        input=json.dumps(data) if data is not None else None,
        capture_output=True,
        text=True,
        timeout=90,
    )
    expected = [status] if isinstance(status, int) else status
    assert r.returncode in expected, (args, r.returncode, r.stdout, r.stderr)
    return [json.loads(line) for line in r.stdout.splitlines()]


cli("new", str(project), "--unencrypted", "--no-open")


def edit(src):
    return {
        "cozy/edit": {
            "fps": 24,
            "resolution": "720p",
            "timeline": {"tracks": [{"clips": [{"clip": src, "in": 0, "out": 24}]}]},
        }
    }


cli("apply", "-f", "-", data={"source": {"kind": "video", "takes": [{"file": str(work / "clip.mp4")}]}})
cli("apply", "-f", "-", data={"first": edit("<source.1>"), "second": edit("<source.1>")})
args = ("render", "first", "--on", "local", "--action-id", "rewrite", "--detach")
(r,) = cli(*args)
assert r["type"] == "receipt" and r["handle"] == "render:rewrite" and r["added"] == 1 and len(r["jobs"]) == 1, r
assert r["jobs"][0]["name"] == "first" and r["jobs"][0]["job_id"], r

# Separation of a caller's response deadline and the underlying action.
pending = cli("run", "wait", r["handle"], "--timeout", "0s", status=(0, 3))[-1]
assert pending["type"] in ("pending", "rendered"), pending


def completed():
    record = cli("run", "wait", r["handle"], "--timeout", "60s")[-1]
    assert record["type"] == "rendered" and record["handle"] == r["handle"], record
    (take,) = record["outcomes"]
    assert take["job_id"] == r["jobs"][0]["job_id"] and take["name"] == "first" and take["number"] == 1, take
    assert Path(take["file"]).is_file(), take
    return take


take = completed()
if os.environ.get("RESTART_RENDER_CHECK") == "1":
    cli("restart")
assert cli(*args)[0] == r
conflict = cli("render", "second", "--on", "local", "--action-id", "rewrite", "--detach", status=range(1, 10))[-1]
assert conflict["error"]["code"] == "idempotency_conflict", conflict

# Turn the board over; the first action still names the original durable take.
cli("render", "second", "--on", "local")
assert completed()["file"] == take["file"]

# The first immutable result survives a change to the same node's live cut.
doc = cli("get", "first")[0]["nodes"]
doc["first"]["cozy/edit"]["timeline"]["tracks"][0]["clips"][0]["out"] = 12
cli("apply", "-f", "-", data=doc)
cli("render", "first", "--on", "local")
assert completed()["file"] == take["file"]
assert len(cli("get", "first", "--takes")[0]["nodes"]["first"]["takes"]) == 2
unknown = cli("run", "wait", "render:never-submitted", status=range(1, 10))[-1]
assert unknown["error"]["code"] == "render_action_not_found", unknown
print("durable-render-actions OK")
PY

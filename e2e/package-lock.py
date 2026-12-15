"""Exercise Calcifer's retained package-lock API without a public CLI command."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.error
from urllib.parse import quote
import urllib.request
import uuid

from test_hub import require_ci_test_hub
from warm import OUTSIDE, local_code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--stage-code", default=os.environ.get("RUN_CODE_STAGE"))
    parser.add_argument("--cozy", default=os.environ.get("COZY", "cozy"))
    parser.add_argument("--root", action="store_true")
    parser.add_argument("--upgrade-package", action="append", default=[])
    args = parser.parse_args()
    hub = os.environ.get("COZY_HUB_URL", "")
    require_ci_test_hub(hub)
    directory = args.directory.resolve(strict=True)
    holder = json.loads(next((p for p in ([Path(os.environ["XDG_RUNTIME_DIR"]) / "cozy/calcifer.lock.holder"] if os.environ.get("XDG_RUNTIME_DIR") else []) + [Path.home() / ".cozy/run/calcifer.lock.holder", Path.home() / ".cozy/calcifer/calcifer.lock.holder"] if p.exists()), Path.home() / ".cozy/run/calcifer.lock.holder").read_text())
    base = "http://" + holder["address"]
    headers = {"Authorization": "Bearer " + holder["token"]}
    # Local code is project data: in a project, its files go to that project and it locks there.
    project = project_of(base, headers, directory)
    if project is None:
        code, _ = local_code(base, headers, directory, args.stage_code)
        route, cwd = "/v1/runs", OUTSIDE
    else:
        staged = json.loads(subprocess.check_output([args.stage_code, str(directory)], text=True))
        for left in staged["left"]:
            print("left out of code: " + left, file=sys.stderr)
        headers = headers
        for file in staged["files"]:
            upload_project(base, headers, project, file["digest"], Path(file["path"]).read_bytes())
        upload_project(base, headers, project, staged["code"]["tree"], staged["document"].encode())
        code = staged["code"]
        route, cwd = "/v1/projects/" + quote(project, safe="") + "/runs/submit", directory
    request = {"target": "cozy/package_lock", "code": code, "hub": hub,
        "input": {"root": args.root, "upgrade": args.upgrade_package}}
    if project is not None:
        request["project"] = project
    call = urllib.request.Request(base + route, data=json.dumps(request).encode(), headers={
        **headers, "Content-Type": "application/json", "Idempotency-Key": str(uuid.uuid4()),
    })
    with urllib.request.urlopen(call) as response:
        run = json.load(response)["run"]
    if run["status"] not in {"completed", "failed", "canceled"}:
        # Run numbers belong to a project: follow from where it was submitted.
        followed = subprocess.run([args.cozy, "--json", "--full", "run", "watch", run["id"] if project is None else str(run["number"])],
            capture_output=True, text=True, cwd=cwd)
        print(followed.stderr, file=sys.stderr, end="")
        for line in followed.stdout.splitlines():
            value = json.loads(line)
            candidate = value.get("run", value)
            if candidate.get("id") == run["id"]:
                run = candidate
    result = run.get("result") or {}
    if run["status"] != "completed":
        print(json.dumps(result if "error" in result else {"error": run.get("reason")}), file=sys.stderr)
        return 1
    path = directory / "uv.lock"
    if result["changed"]:
        temporary = path.with_name("uv.lock." + uuid.uuid4().hex)
        try:
            temporary.write_bytes(result["lock"].encode())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    print(json.dumps({**result, "lock": str(path)}))
    return 0


def project_of(base: str, headers: dict[str, str], directory: Path) -> str | None:
    """The id of the project holding `directory`, as Calcifer resolves it; None outside one."""
    url = base + "/v1/projects/" + quote(str(directory), safe="") + "/address"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers)) as response:
            project: str = json.load(response)["id"]
            return project
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def upload_project(base: str, headers: dict[str, str], project: str, digest: str, data: bytes) -> None:
    call = urllib.request.Request(base + "/v1/project-files/" + digest + "?project=" + quote(project, safe=""), data=data, method="PUT",
        headers={**headers, "Content-Type": "application/octet-stream", "Content-Length": str(len(data))})
    with urllib.request.urlopen(call):
        pass


if __name__ == "__main__":
    try:
        sys.exit(main())
    except urllib.error.HTTPError as error:
        print(error.read().decode(), file=sys.stderr)
        sys.exit(1)

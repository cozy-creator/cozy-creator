"""What the page asks of a project that no CLI verb does, for the gate's fixtures (the current folder is the project; 0.24 has
no `cozy project` verbs). Each prints JSON on stdout; a refusal goes to stderr and exits 1.
    page.py import <project> <file> [--name N] [--description D]    the file as a box, as a drop on the canvas
    page.py add <project> <name> --tool T [--fields JSON]           a tool's box, as a drop on the canvas (`<name>` exactly)
    page.py boxes <project> [file]                                   a JSON array of boxes (file, else stdin), each a POST
                                                                     /assets body {name, tool, kind, fields, at}, made in order
    page.py set <project> <name> [--fields JSON] [--tool T]          a box's fields set (null clears one), as the page edits it
    page.py rename <project> <from> <to>                             a box renamed, and every mention of it
    page.py render <project> --on M[,M]|auto [--n N] [--approve] [--pickup '<take>' FRAME] [--wait A,B] [--queue] <name>...
                                                                     a render, followed until each name's (or --wait's) new
                                                                     versions land: one JSON line each, exit 1 on a failure.
                                                                     `auto`: none, as the page sends with no machine chosen, for
                                                                     Calcifer to place (board's `on` says where); --queue:
                                                                     asked, not followed
    page.py approve <project> <name> <version>                       a version approved, as a double tap on its take does
    page.py asset <project> <name>...                                each box and its versions, a JSON line each
    page.py board <project>                                          the project's render as the page shows it
    page.py cancel <project> <name>...                               their jobs canceled, as the page cancels them
    page.py tools <project>                                          the tools a box can be, as the page lists them
    page.py fit <project> <name>...                                  how this computer would render them, as the page asks
                                                                     before a render here alone
    page.py undo <project>                                           the newest edit that stands undone, as Undo does
    page.py history <project>                                        the project's history, newest first
    page.py show <project>                                           the project shown, as an open page holds it (`GET /v1/events`, then
                                                                     `PUT /v1/events/{stream}`): its boxes' renders guessed and their
                                                                     machines made ready (cl-1104) until this ends; one JSON line once shown
<project> is its folder, which names it in a route."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import cast
import urllib.error
import urllib.parse
import urllib.request
import uuid

Json = dict[str, object]
HOLDER = json.loads(next((p for p in ([Path(os.environ["XDG_RUNTIME_DIR"]) / "cozy/calcifer.lock.holder"] if os.environ.get("XDG_RUNTIME_DIR") else []) + [Path.home() / ".cozy/run/calcifer.lock.holder", Path.home() / ".cozy/calcifer/calcifer.lock.holder"] if p.exists()), Path.home() / ".cozy/run/calcifer.lock.holder").read_text())
BASE, AUTH = "http://" + HOLDER["address"], {"Authorization": "Bearer " + HOLDER["token"]}
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
# A render whose names show no run and no new version for this long made nothing.
IDLE_S = 600
# What a version's main file is, and how long it may take to land here once the version stands.
MEDIA, LAND_S = ("image", "video", "audio"), 900


def call(method: str, route: str, body: bytes | None = None, kind: str = "application/json", timeout: float = 60) -> Json:
    # The page says who it is, as the history shows each edit's editor.
    headers = {**AUTH, "Content-Type": kind, "Cozy-Client": "page e2e"}
    if method == "POST":
        headers["Idempotency-Key"] = str(uuid.uuid4())
    with OPENER.open(urllib.request.Request(BASE + route, data=body, method=method, headers=headers), timeout=timeout) as response:
        said = response.read()
    return cast(Json, json.loads(said)) if said.strip() else {}


def project(folder: str) -> str:
    return "/v1/projects/" + urllib.parse.quote(str(Path(folder).resolve()), safe="")


def held(data: bytes, folder: str) -> str:
    """The file in the project's own content store, as the page sends it: its digest."""
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    route = "/v1/project-files/" + digest + "?project=" + urllib.parse.quote(str(Path(folder).resolve()), safe="")
    try:
        OPENER.open(urllib.request.Request(BASE + route, headers=AUTH, method="HEAD"), timeout=30).close()
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
        call("PUT", route, data, "application/octet-stream", timeout=600)
    return digest


def asset(folder: str, name: str) -> Json:
    return call("GET", project(folder) + "/assets/" + urllib.parse.quote(name, safe=""))


def read(folder: str) -> Json:
    return call("GET", project(folder) + "?assets=false")


def render(args: argparse.Namespace) -> int:
    names: list[str] = args.names
    # None: the page's ask with no machine chosen, which Calcifer places as a `cozy run` naming none (cl-894).
    on: list[str] = [] if args.on == "auto" else args.on.split(",")
    waited = [] if args.queue else args.wait.split(",") if args.wait else names
    before = {name: len(cast(list[object], asset(args.project, name)["versions"])) for name in waited}
    ask: Json = {"names": names, "n": args.n, "on": on, "approve": args.approve}
    if args.pickup:
        ask["pickup"] = {"take": args.pickup[0], "out_frame": int(args.pickup[1])}
    print(json.dumps({"on": on, "asked": call("POST", project(args.project) + "/runs", json.dumps(ask).encode())}), flush=True)
    left, quiet, failed, made = dict(before), time.monotonic(), False, dict[str, float]()
    while left:
        time.sleep(3)
        # A box made here (an edit) has no run: its job on the board, and how far it's rendered, say it's going.
        going = {cast(Json, job).get("asset") for job in cast(list[object], cast(Json, read(args.project).get("board") or {}).get("jobs", []))
                 if cast(Json, job).get("state") in ("waiting", "running")}
        for name in list(left):
            state = asset(args.project, name)
            row, versions = cast(Json, state["asset"]), cast(list[Json], state["versions"])
            if row.get("making") or row.get("rendering") is not None or name in going:
                quiet = time.monotonic()
            new, absent = versions[left[name]:], list[str]()
            if len(new) >= args.n:
                # A version stands before its picture, clip or sound has landed here: followed until it has (LAND_S at most).
                made.setdefault(name, time.monotonic())
                absent = [key for version in new for key, file in cast(Json, version["files"]).items() if key in MEDIA and cast(Json, file).get("absent")]
                if absent and time.monotonic() - made[name] < LAND_S:
                    quiet = time.monotonic()
                    continue
                if absent:
                    print(f"{name}: {', '.join(absent)} not here {LAND_S} s after its version stood", file=sys.stderr)
            if len(new) >= args.n or (row.get("failure") and not row.get("making")):
                print(json.dumps(state), flush=True)
                failed |= len(new) < args.n or bool(absent)
                del left[name]
        if left and time.monotonic() - quiet > IDLE_S:
            print(f"nothing made of {', '.join(left)} in {IDLE_S} s", file=sys.stderr)
            return 1
    return 1 if failed else 0


def show(folder: str) -> int:
    """The project shown on an events stream, as a page shows it, until this process ends."""
    shown = str(read(folder)["id"])
    request = urllib.request.Request(BASE + "/v1/events", headers={**AUTH, "Accept": "text/event-stream", "Cozy-Client": "page e2e"})
    with OPENER.open(request) as stream:
        for raw in stream:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            event = cast(Json, json.loads(line[5:]))
            if event.get("type") == "hello":
                held = call("PUT", "/v1/events/" + str(event["stream"]), json.dumps({"projects": [shown]}).encode())
                print(json.dumps({"stream": event["stream"], "held": held.get("held")}), flush=True)
                break
        for _ in stream:
            pass
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    verbs = parser.add_subparsers(dest="verb", required=True)
    one = verbs.add_parser("import")
    one.add_argument("project")
    one.add_argument("file")
    one.add_argument("--name")
    one.add_argument("--description")
    one = verbs.add_parser("add")
    one.add_argument("project")
    one.add_argument("name")
    one.add_argument("--tool", required=True)
    one.add_argument("--fields", default="{}")
    one = verbs.add_parser("boxes")
    one.add_argument("project")
    one.add_argument("file", nargs="?")
    one = verbs.add_parser("set")
    one.add_argument("project")
    one.add_argument("name")
    one.add_argument("--fields", default="{}")
    one.add_argument("--tool")
    one = verbs.add_parser("rename")
    one.add_argument("project")
    one.add_argument("source", metavar="from")
    one.add_argument("to")
    one = verbs.add_parser("render")
    one.add_argument("project")
    one.add_argument("--on", required=True)
    one.add_argument("--n", type=int, default=1)
    one.add_argument("--approve", action="store_true")
    one.add_argument("--pickup", nargs=2, metavar=("TAKE", "FRAME"))
    one.add_argument("--wait")
    one.add_argument("--queue", action="store_true")
    one.add_argument("names", nargs="+")
    one = verbs.add_parser("approve")
    one.add_argument("project")
    one.add_argument("name")
    one.add_argument("version")
    one = verbs.add_parser("asset")
    one.add_argument("project")
    one.add_argument("names", nargs="+")
    for verb in ("board", "state", "tools", "undo", "history", "show"):
        verbs.add_parser(verb).add_argument("project")
    for verb in ("cancel", "fit"):
        one = verbs.add_parser(verb)
        one.add_argument("project")
        one.add_argument("names", nargs="+")
    args = parser.parse_args()
    if args.verb == "import":
        ask = {"source": held(Path(args.file).read_bytes(), args.project)}
        ask |= {key: value for key, value in (("name", args.name), ("description", args.description)) if value}
        print(json.dumps(call("POST", project(args.project) + "/imports", json.dumps(ask).encode())))
    elif args.verb == "add":
        drop: Json = {"tool": args.tool, "name": args.name, "exact": True, "fields": json.loads(args.fields)}
        print(json.dumps(call("POST", project(args.project) + "/assets", json.dumps(drop).encode())))
    elif args.verb == "boxes":
        for box in json.loads(Path(args.file).read_text() if args.file else sys.stdin.read()):
            print(json.dumps(call("POST", project(args.project) + "/assets", json.dumps({"tool": "", "exact": True} | box).encode())), flush=True)
    elif args.verb == "set":
        patch: Json = {"fields": json.loads(args.fields)} | ({"tool": args.tool} if args.tool is not None else {})
        print(json.dumps(call("PATCH", project(args.project) + "/assets/" + urllib.parse.quote(args.name, safe=""), json.dumps(patch).encode())))
    elif args.verb == "rename":
        print(json.dumps(call("POST", project(args.project) + "/rename", json.dumps({"from": args.source, "to": args.to}).encode())))
    elif args.verb == "render":
        return render(args)
    elif args.verb == "approve":
        print(json.dumps(call("POST", project(args.project) + "/approve", json.dumps({"name": args.name, "version": args.version}).encode())))
    elif args.verb == "fit":
        print(json.dumps(call("POST", project(args.project) + "/fit", json.dumps({"names": args.names}).encode())))
    elif args.verb == "cancel":
        print(json.dumps(call("POST", project(args.project) + "/cancel", json.dumps({"names": args.names}).encode())))
    elif args.verb == "undo":
        print(json.dumps(call("POST", project(args.project) + "/history/undo", b"{}")))
    elif args.verb == "history":
        print(json.dumps(call("GET", project(args.project) + "/history")))
    elif args.verb == "board":
        print(json.dumps(read(args.project).get("board")))
    elif args.verb == "state":
        print(json.dumps(read(args.project)))
    elif args.verb == "show":
        return show(args.project)
    elif args.verb == "tools":
        print(json.dumps(call("GET", "/v1/tools?" + urllib.parse.urlencode({"project": str(read(args.project)["id"])}))))
    else:
        for name in args.names:
            print(json.dumps(asset(args.project, name)))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except urllib.error.HTTPError as error:
        print(error.read().decode(), file=sys.stderr)
        sys.exit(1)

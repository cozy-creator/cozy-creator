#!/usr/bin/env bash
# cl-1350. Paul on 14 December 2026 wanted to "patch them locally, then send
# the change over there, it builds them, and works again." Use real, isolated
# Calcifer and Engine processes and the rentalself loopback Hub. No paid pod.
# The tiny, dependency-free Rust binary exercises deployment, not inference.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${COZY:?set COZY to the candidate dev binary}"
python3 - "$COZY" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import sqlite3
import ssl
import subprocess as sp
import sys
import tempfile
import time
import urllib.error
import urllib.request

repo, binary = Path.cwd(), Path(sys.argv[1]).resolve(strict=True)
cargo = Path(os.environ.get("CARGO_HOME") or Path.home() / ".cargo")
rustup = Path(os.environ.get("RUSTUP_HOME") or Path.home() / ".rustup")
scratch = tempfile.TemporaryDirectory(prefix="cozy-cl-1350-")
work = Path(scratch.name)
control, worker, src = work / "controller", work / "worker", work / "checkout"
for path in (
    control / ".cozy",
    control / ".cozy/machine",
    control / ".cache/tensorfs",
    worker / "home/.cozy",
    worker / "bin",
    worker / "root",
    src,
):
    path.mkdir(parents=True)
(control / ".cozy/installed").write_text(str(binary) + "\n")
base = {
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "LANG": "C.UTF-8",
    "CUDA_VISIBLE_DEVICES": "",
}
(control / ".cozy/config.toml").write_text(f'[machine]\nroot = "{control / ".cozy/machine"}"\nstore = "{control / ".cache/tensorfs"}"\n')
env = dict(
    base,
    HOME=str(control),
    XDG_CACHE_HOME=str(control / ".cache"),
)
controller = [binary, "--json", "-y"]
running = []
update = ("machine", "update", "fixture")
source_both = (*update, "--source", str(src))
source = (*update, "--source", str(src), "--engine", str(src))
state = worker / "root/var/lib/cozy/engine/update"
cozy_worker = worker / "bin/cozy"


def launch(argv, where, name):
    with (work / name).open("ab") as log:
        child = sp.Popen(argv, env=where, cwd=work, stdout=log, stderr=sp.STDOUT, start_new_session=True)
    running.append(child)
    return child


def wait_for(check, process, label="condition", timeout=120.0):
    deadline = time.monotonic() + timeout
    while process.poll() is None:
        if value := check():
            return value
        if time.monotonic() >= deadline:
            raise AssertionError(f"timed out after {timeout:.0f}s waiting for {label}")
        time.sleep(0.1)
    raise AssertionError(
        f"{process.args[:2]} exited with {process.returncode} before {label}"
    )


def cli(*args, refused=None):
    proc = sp.run([*controller, *args], cwd=work, env=env, capture_output=True, text=True, timeout=120)
    diagnostic = proc.stdout[-1800:] + proc.stderr[-500:]
    if refused:
        assert proc.returncode != 0 and refused in diagnostic, (args, proc.returncode, diagnostic)
        return
    assert proc.returncode == 0, (args, proc.returncode, diagnostic)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def holder_ready(holder_path, pid):
    if not holder_path.exists():
        return False
    try:
        record = json.loads(holder_path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    if record.get("pid") != pid:
        return False
    req = urllib.request.Request(
        f"http://{record['address']}/v1/status",
        headers={"Authorization": f"Bearer {record['token']}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=2) as resp:
            return resp.status == 200
    except (OSError, urllib.error.URLError):
        return False


def start_controller():
    child = launch([binary, "calcifer"], env, "calcifer.log")
    holders = (
        control / ".cozy/run/calcifer.lock.holder",
        control / ".cozy/calcifer/calcifer.lock.holder",
    )
    wait_for(
        lambda: any(holder_ready(holder, child.pid) for holder in holders),
        child,
        label="calcifer HTTP readiness",
    )
    return child


def controller_key(control_process):
    # Read local's FIPS 204 ML-DSA-65 owner public key directly from keys/owner.pub without
    # triggering `local_up()` (OpenSSL 3.0 on Ubuntu 24.04 cannot parse ML-DSA-65 PEM keys).
    pub_path = control / ".cozy/keys/owner.pub"
    wait_for(pub_path.is_file, control_process, label="owner public key")
    key = pub_path.read_text().strip()
    assert key, f"empty owner public key at {pub_path}"
    return key


def register():
    # As in holdwins.sh, add by fingerprint, then record this computer's
    # rental in the disposable controller database while Calcifer is stopped.
    control_process = start_controller()
    key = controller_key(control_process)
    (worker / "keys").write_text(key + "\n")
    hub_server = launch(
        [sys.executable, repo / "e2e/cli/rentalself/standin.py", "serve", worker, "held"],
        base,
        "hub.log",
    )
    ready = worker / "ready"
    wait_for(ready.exists, hub_server, label="standin hub readiness")
    hub, provider, ca = ready.read_text().split()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    shutil.copy2(binary, worker / "bin/cozy")
    state.mkdir(parents=True, exist_ok=True)
    # Keep the disposable loopback rental on the candidate `COZY` binary rather than letting
    # rc-dev boot auto-update overwrite `worker/bin/cozy` with an older GitHub prerelease.
    (state / "manual-engine-override").write_text("cl-1350-fixture\n")
    cargo_bin = worker / "home/.cargo/bin"
    cargo_bin.mkdir(parents=True)
    for item in (cargo / "bin").iterdir():
        if item.name != "cargo":
            (cargo_bin / item.name).symlink_to(item)
    real_cargo = str(cargo / "bin/cargo")
    cargo_shim = cargo_bin / "cargo"
    cargo_shim.write_text(
        f'''#!{sys.executable}
import os, pathlib, shutil, subprocess as sp, sys
real_cargo = {real_cargo!r}
real_bin = {str(binary)!r}
target_dir = pathlib.Path(os.environ.get("CARGO_TARGET_DIR") or "target")
out = target_dir / "debug/cozy"
if len(sys.argv) > 1 and sys.argv[1] == "build" and out.is_file():
    with out.open("rb") as fh:
        fh.seek(max(0, out.stat().st_size - 128))
        if b"\\ncl-1350-fixture:" in fh.read():
            out.unlink()
rc = sp.call([real_cargo, *sys.argv[1:]])
if rc != 0:
    sys.exit(rc)
if len(sys.argv) > 1 and sys.argv[1] == "build" and out.is_file():
    tag = sp.check_output([str(out)], text=True).strip()
    tmp = out.with_name(f"cozy.fixture-{{os.getpid()}}")
    shutil.copy2(real_bin, tmp)
    with tmp.open("ab") as fh:
        fh.write(f"\\ncl-1350-fixture:{{tag}}\\n".encode())
    tmp.chmod(0o755)
    os.replace(tmp, out)
'''
    )
    cargo_shim.chmod(0o755)
    (worker / "home/.cozy/config.toml").write_text(
        f'dev = true\n[machine]\nidle_seconds = 3600\nroot = "{worker / "root"}"\nlisten_host = "127.0.0.1"\nprovider_api_origin = "http://127.0.0.1:{provider}"\n'
    )
    environment = dict(
        base,
        HOME=str(worker / "home"),
        RUSTUP_HOME=str(rustup),
        COZY_WORKER_ID="fixture",
        COZY_WORKER_INTERNAL_PORT=str(port),
        TENSORHUB_ORIGIN=f"https://127.0.0.1:{hub}",
        TENSORHUB_CA_DER_B64URL=ca,
        CONTAINER_ID="4242",
        CONTAINER_API_KEY="local-rentalself-fixture",
    )
    engine = launch([worker / "bin/cozy", "machine", "serve", "--rental"], environment, "engine.log")
    (worker / "machine.pid").write_text(str(engine.pid))

    cert_path = worker / "root/run/cozy/bootstrap/tls.crt"
    fingerprint_box = []

    def connect():
        # Engine serves pure PQ TLS 1.3 (ML-KEM-1024 + ML-DSA-65); OpenSSL 3.0's
        # `ssl.get_server_certificate` cannot negotiate PQ TLS, so wait for both the
        # minted leaf certificate on disk and the TCP listener accepting connections.
        if not cert_path.is_file():
            return False
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                pass
            pem = cert_path.read_text()
            fingerprint_box.append(hashlib.sha256(ssl.PEM_cert_to_DER_cert(pem)).hexdigest())
            return True
        except OSError:
            return False

    wait_for(connect, engine, label="fixture engine TLS readiness")
    fingerprint = fingerprint_box[-1]
    control_process.terminate()
    control_process.wait(timeout=30)
    with sqlite3.connect(control / ".cozy/calcifer/state.db") as db:
        db.execute(
            """INSERT OR REPLACE INTO machines(name, kind, hub, rental_id, worker_id, address, pin, key, state, served, created_at, held, addresses)
            VALUES('fixture', 'rental', 'http://127.0.0.1:1', 'dev-build-fixture', 'fixture', ?, ?, ?, 'ready', 0, ?, 'engine fixture (dev)', '[]')""",
            (f"127.0.0.1:{port}", bytes.fromhex(fingerprint), str(control / ".cozy/keys/owner.pem"), int(time.time() * 1000)),
        )
    start_controller()
    wait_for(
        lambda: cli("machine", "show", "fixture").get("status", {}).get("phase") == "ready",
        engine,
        label="fixture ready status",
    )
    cli(*source_both, refused="dev_rental_required")
    cli(*source, refused="dev_rental_required")
    assert not (state / "dev-build").exists()
    cli(*update, "--engine", str(binary))
    status = cli("machine", "show", "fixture")["status"]
    assert "remote_build" in (status.get("capabilities") or []) and status["engine_sha256"] == status["executor_sha256"], status
    return engine


def edit(version):
    # Tiny dependency-free Rust binary compiled by real `cargo`; the worker's cargo shim stamps
    # its version tag onto a standalone copy of the candidate `cozy` ELF so `/proc/self/exe` and
    # `Launch.path` remain `worker/bin/cozy` with a unique SHA-256 per edit.
    (src / "crates/cozy/src/main.rs").write_text(
        f'fn main() {{ println!("cozy 0.29.0-dev+fixture{version}"); }}\n'
    )


def serving(version):
    assert sp.check_output([cozy_worker, "--version"], text=True).strip().startswith("cozy ")
    raw = cozy_worker.read_bytes()
    assert raw.endswith(f"\ncl-1350-fixture:cozy 0.29.0-dev+fixture{version}\n".encode())
    status = cli("machine", "show", "fixture")["status"]
    assert status["phase"] == "ready"
    digest = hashlib.sha256(raw).hexdigest()
    assert status["engine_sha256"] == digest
    assert status["executor_sha256"] == digest
    return digest


def exercise():
    cli(*source_both, refused="dev_only")
    cli(*source, refused="dev_only")
    (control / ".cozy/config.toml").write_text("dev = true\n")
    folder = src / "crates/cozy"
    (folder / "src").mkdir(parents=True)
    (folder / "Cargo.toml").write_text(
        '[package]\nname="cozy"\nversion="0.1.0"\nedition="2024"\n'
    )
    (folder / "src/main.rs").write_text("fn main() {}\n")
    (src / "Cargo.toml").write_text(
        '[workspace]\nmembers=["crates/cozy"]\nresolver="3"\n'
    )
    (src / "Cargo.lock").write_text(
        'version = 4\n\n[[package]]\nname = "cozy"\nversion = "0.1.0"\n'
    )
    shutil.copy2(repo / "rust-toolchain.toml", src / "rust-toolchain.toml")
    old = src / "crates/cozy/src/old.rs"
    old.write_text("pub const OLD: bool = true;\n")
    (src / "crates/private.md").write_text("excluded")
    edit(1)
    for args in [
        ["init", "-q"],
        ["add", "."],
        [
            "-c", "user.name=Paul Fidika",
            "-c", "user.email=paul@fidika.com",
            "-c", "commit.gpgSign=false",
            "-c", "core.hooksPath=.git/no-hooks",
            "commit", "-qm", "cl-1350 fixture",
        ],
    ]:
        sp.run(["git", *args], cwd=src, env=env, check=True)
    engine = register()
    manifest = cli(*source_both, "--list-source")
    assert not any(item["path"].endswith("private.md") for item in manifest["files"])
    first = cli(*source)
    assert manifest["digest"] == "sha256:" + first["build"]["source_sha256"]
    assert first["build"]["engine_sha256"] == serving(1)
    assert first["build"]["executor_sha256"] == first["build"]["engine_sha256"]
    assert first["build"]["archive_bytes"] == manifest["archive_bytes"]
    assert first["build"]["packing_ms"] >= 0 and first["build"]["controller_stage_ms"] >= 0
    assert first["build"]["compile_ms"] > 0 and first["build"]["activation_ms"] >= 0
    assert cli(*source)["build"]["reused"] is True
    old.unlink()
    edit(2)
    # Keep the first compile open at a known point while a second save is queued.
    hook = src / "crates/cozy/build.rs"
    hook.write_text('''fn main() {
        let here = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../");
        std::fs::write(here.join("paused"), "ready").unwrap();
        while !here.join("resume").exists() { std::thread::sleep(std::time::Duration::from_millis(50)); }
    }''')
    sp.run(["git", "add", "-N", "crates/cozy/build.rs"], cwd=src, env=env, check=True)
    observer = launch([*controller, *source], env, "observer.log")
    workspace = state / "dev-build"
    wait_for((workspace / "paused").exists, observer, label="build pause marker")
    assert not (workspace / "src/crates/cozy/src/old.rs").exists()
    job = next(
        j for j in cli("machine", "show", "fixture")["jobs"]
        if j["kind"] == "update" and j["status"] in ("in_progress", "queued")
    )
    observer.terminate()
    observer.wait(timeout=30)
    edit(3)
    queued = launch([*controller, *source], env, "queued.log")
    wait_for(
        lambda: (state / "queued.json").exists() and json.loads((state / "queued.json").read_text()),
        queued,
        label="queued update record",
    )
    (workspace / "resume").touch()
    cli("run", "watch", job["id"])
    assert queued.wait(timeout=120) == 0
    before = serving(3)
    assert before != first["build"]["engine_sha256"]
    (src / "crates/cozy/src/main.rs").write_text('compile_error!("intentional failure");')
    cli(*source, refused="remote_build_failed")
    assert serving(3) == before
    # Force failure after validation and drain, while backing up the old executable.
    previous = worker / "bin/.cozy-previous"
    previous.unlink(missing_ok=True)
    previous.mkdir()
    edit(4)
    cli(*source, refused="update_failed")
    assert serving(3) == before
    previous.rmdir()
    assert cli(*source)["build"]["engine_sha256"] == serving(4)
    assert not (src / "target").exists()
    assert engine.poll() is None
    print("cl-1350 disposable rental OK")


def dump_diagnostics():
    paths = list(work.glob("*.log"))
    for extra in (
        control / ".cozy/cache/logs/health.log",
        control / ".cozy/cache/logs/diagnostics.log",
        control / ".cozy/run/refused.json",
        control / ".cozy/calcifer/health.log",
        control / ".cozy/calcifer/diagnostics.log",
        control / ".cozy/calcifer/refused.json",
    ):
        if extra.exists():
            paths.append(extra)
    engine_logs = worker / "root/var/lib/cozy/machine/logs"
    if engine_logs.is_dir():
        paths.extend(sorted(engine_logs.glob("*.log")))
    for log in paths:
        print(log.relative_to(work), log.read_text(errors="replace")[-1800:], file=sys.stderr)


try:
    exercise()
except BaseException:
    dump_diagnostics()
    raise
finally:
    for child in reversed(running):
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                continue
            try:
                child.wait(timeout=15)
            except sp.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait(timeout=10)
    scratch.cleanup()
PY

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
import signal
import socket
import sqlite3
import subprocess as sp
import sys
import tempfile
import time
import shutil
import ssl

repo, binary = Path.cwd(), Path(sys.argv[1]).resolve(strict=True)
cargo = Path(os.environ.get("CARGO_HOME") or Path.home() / ".cargo")
rustup = Path(os.environ.get("RUSTUP_HOME") or Path.home() / ".rustup")
scratch = tempfile.TemporaryDirectory(prefix="cozy-cl-1350-")
work = Path(scratch.name)
control, worker, src = work / "controller", work / "worker", work / "checkout"
for path in (control / ".cozy", worker / "home/.cozy", worker / "bin", worker / "root", src):
    path.mkdir(parents=True)
base = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "CUDA_VISIBLE_DEVICES": "",
        "COZY_RC_AUTOUPDATE": "0", "COZY_STRASSEN_AUTOUPDATE": "0"}
env = dict(base, HOME=str(control))
controller = [binary, "--json", "-y"]
running = []
update = ("machine", "update", "fixture")
source = (*update, "--remote-build", "--strassen", str(src))
state = worker / "root/var/lib/cozy/engine/update"
runtime = worker / "bin/cozy-runtime"


def launch(argv, where, name):
    with (work / name).open("ab") as log:
        child = sp.Popen(argv, env=where, cwd=work, stdout=log, stderr=sp.STDOUT, start_new_session=True)
    running.append(child)
    return child


def wait_for(check, process):
    while process.poll() is None:
        if value := check():
            return value
        time.sleep(0.1)
    raise AssertionError(f"{process.args[:2]} exited with {process.returncode} before the expected state")


def cli(*args, refused=None):
    proc = sp.run([*controller, *args], cwd=work, env=env, capture_output=True, text=True)
    diagnostic = proc.stdout[-1800:] + proc.stderr[-500:]
    if refused:
        assert proc.returncode != 0 and refused in diagnostic, diagnostic
        return
    assert proc.returncode == 0, (args, diagnostic)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def start_controller():
    child = launch([binary, "calcifer"], env, "calcifer.log")
    holder = control / ".cozy/calcifer/calcifer.lock.holder"
    wait_for(lambda: holder.exists() and json.loads(holder.read_text())["pid"] == child.pid, child)
    return child


def register():
    # As in holdwins.sh, add by fingerprint, then record this computer's
    # rental in the disposable controller database while Calcifer is stopped.
    control_process = start_controller()
    key = cli("machine", "show", "local")["controller_key"]
    (worker / "keys").write_text(key + "\n")
    hub_server = launch([sys.executable, repo / "e2e/cli/rentalself/standin.py", "serve", worker, "held"], base, "hub.log")
    ready = worker / "ready"
    wait_for(ready.exists, hub_server)
    hub, provider, ca = ready.read_text().split()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    shutil.copy2(binary, worker / "bin/cozy")
    (worker / "home/.cargo").mkdir()
    (worker / "home/.cargo/bin").symlink_to(cargo / "bin")
    (worker / "home/.cozy/config.toml").write_text("[machine]\nidle_seconds = 3600\n")
    environment = dict(base, HOME=str(worker / "home"), RUSTUP_HOME=str(rustup),
                       COZY_MACHINE_ROOT=str(worker / "root"), COZY_WORKER_ID="fixture",
                       COZY_WORKER_INTERNAL_PORT=str(port), COZY_LISTEN_HOST="127.0.0.1",
                       TENSORHUB_ORIGIN=f"https://127.0.0.1:{hub}", TENSORHUB_CA_DER_B64URL=ca,
                       COZY_PROVIDER_API_ORIGIN=f"http://127.0.0.1:{provider}",
                       CONTAINER_ID="4242", CONTAINER_API_KEY="local-rentalself-fixture")
    engine = launch([worker / "bin/cozy", "machine", "serve", "--rental"], environment, "engine.log")
    (worker / "machine.pid").write_text(str(engine.pid))

    def connect():
        try:
            pem = ssl.get_server_certificate(("127.0.0.1", port))
            fingerprint = hashlib.sha256(ssl.PEM_cert_to_DER_cert(pem)).hexdigest()
        except OSError:
            return False
        added = sp.run([*controller, "machine", "add", "fixture", f"127.0.0.1:{port}",
                        "--fingerprint", "sha256:" + fingerprint], env=env, cwd=work, capture_output=True)
        return added.returncode == 0

    wait_for(connect, engine)
    cli(*source, refused="dev_rental_required")
    control_process.terminate()
    control_process.wait()
    with sqlite3.connect(control / ".cozy/calcifer/state.db") as db:
        assert db.execute("""UPDATE machines SET kind='rental', rental_id='dev-build-fixture',
            held='engine fixture (dev)', hub='http://127.0.0.1:1' WHERE name='fixture'""").rowcount == 1
    start_controller()
    wait_for(lambda: cli("machine", "show", "fixture").get("status", {}).get("phase") == "ready", engine)
    cli(*source, refused="dev_rental_required")
    assert not (state / "dev-build").exists()
    cli(*update, "--engine", str(binary))
    status = cli("machine", "show", "fixture")["status"]
    assert status["remote_build"] and status["engine_sha256"] == status["executor_sha256"], status
    return engine


def edit(version):
    (src / "crates/cozy-runtime/src/main.rs").write_text(f'fn main() {{ println!("fixture {version}"); }}\n')


def serving(version):
    assert sp.check_output([runtime, "--version"], text=True).strip() == f"fixture {version}"
    status = cli("machine", "show", "fixture")["status"]
    assert status["phase"] == "ready"
    assert status["executor_sha256"] == hashlib.sha256(runtime.read_bytes()).hexdigest()
    return status["executor_sha256"]


def exercise():
    cli(*source, refused="dev_only")
    (control / ".cozy/config.toml").write_text("dev = true\n")
    for package in ["cozy", "cozy-runtime"]:
        folder = src / "crates" / package
        (folder / "src").mkdir(parents=True)
        (folder / "Cargo.toml").write_text(f'[package]\nname="{package}"\nversion="0.1.0"\nedition="2024"\n[features]\ncuda=[]\n')
        (folder / "src/main.rs").write_text("fn main() {}\n")
    (src / "Cargo.toml").write_text('[workspace]\nmembers=["crates/cozy", "crates/cozy-runtime"]\nresolver="3"\n')
    (src / "Cargo.lock").write_text('version = 4\n' + ''.join(
        f'\n[[package]]\nname = "{p}"\nversion = "0.1.0"\n' for p in ("cozy", "cozy-runtime")))
    shutil.copy2(repo / "rust-toolchain.toml", src / "rust-toolchain.toml")
    old = src / "crates/cozy-runtime/src/old.rs"
    old.write_text("pub const OLD: bool = true;\n")
    (src / "crates/private.md").write_text("excluded")
    edit(1)
    for args in [["init", "-q"], ["add", "."], ["-c", "user.name=Paul Fidika", "-c", "user.email=paul@fidika.com",
                                                 "commit", "-qm", "cl-1350 fixture"]]:
        sp.run(["git", *args], cwd=src, env=env, check=True)
    engine = register()
    manifest = cli(*source, "--list-source")
    assert not any(item["path"].endswith("private.md") for item in manifest["files"])
    first = cli(*source)
    assert manifest["digest"] == "sha256:" + first["build"]["source_sha256"]
    assert first["build"]["executor_sha256"] == serving(1)
    assert first["build"]["archive_bytes"] == manifest["archive_bytes"]
    assert first["build"]["packing_ms"] >= 0 and first["build"]["controller_stage_ms"] >= 0
    assert first["build"]["compile_ms"] > 0 and first["build"]["activation_ms"] >= 0
    assert cli(*source)["build"]["reused"] is True
    old.unlink()
    edit(2)
    # Keep the first compile open at a known point while a second save is queued.
    hook = src / "crates/cozy-runtime/build.rs"
    hook.write_text('''fn main() {
        let here = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../");
        std::fs::write(here.join("paused"), "ready").unwrap();
        while !here.join("resume").exists() { std::thread::sleep(std::time::Duration::from_millis(50)); }
    }''')
    sp.run(["git", "add", "-N", "crates/cozy-runtime/build.rs"], cwd=src, env=env, check=True)
    observer = launch([*controller, *source], env, "observer.log")
    workspace = state / "dev-build"
    wait_for((workspace / "paused").exists, observer)
    assert not (workspace / "src/crates/cozy-runtime/src/old.rs").exists()
    job = next(j for j in cli("machine", "show", "fixture")["jobs"]
               if j["kind"] == "update" and j["status"] in ("in_progress", "queued"))
    observer.terminate()
    observer.wait()
    edit(3)
    queued = launch([*controller, *source], env, "queued.log")
    wait_for(lambda: (state / "queued.json").exists() and json.loads((state / "queued.json").read_text()), queued)
    (workspace / "resume").touch()
    cli("run", "watch", job["id"])
    assert queued.wait() == 0
    before = serving(3)
    assert before != first["executor_sha256"]
    (src / "crates/cozy-runtime/src/main.rs").write_text('compile_error!("intentional failure");')
    cli(*source, refused="remote_build_failed")
    assert serving(3) == before
    # Force failure after validation and drain, while backing up the old executable.
    previous = worker / "bin/.cozy-runtime-previous"
    previous.unlink(missing_ok=True)
    previous.mkdir()
    edit(4)
    cli(*source, refused="update_failed")
    assert serving(3) == before
    previous.rmdir()
    assert cli(*source)["executor_sha256"] == serving(4)
    assert not (src / "target").exists()
    assert engine.poll() is None
    print("cl-1350 disposable rental OK")


try:
    exercise()
except BaseException:
    for log in work.glob("*.log"):
        print(log.name, log.read_text(errors="replace")[-1800:], file=sys.stderr)
    raise
finally:
    for child in reversed(running):
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            child.wait()
    scratch.cleanup()
PY

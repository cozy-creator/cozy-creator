#!/usr/bin/env bash
# Safe, idempotent, backup-first workstation migration script for resetting
# Cozy-local formats to clean v1 (pre-0.1.0 release cutover).
#
# Dry-run by default: pass `--apply` to execute changes.
# Always stop running `cozy` / Calcifer / Engine services before running `--apply`.
#
# Usage:
#   scripts/migrate-local-to-v1.sh [options]
#
# Options:
#   --apply                    Execute migrations (default is dry-run)
#   --cozy-home <dir>          Cozy home directory (default: $COZY_HOME or ~/.cozy)
#   --tensorfs-dir <dir>       Extra TensorFS store dir to check (repeatable)
#   --project <dir>            Extra project dir (or mounted vault view dir) to check (repeatable)
#   --backup-dir <dir>         Backup destination (default: <cozy-home>/backups/pre-v1-<timestamp>)
#   --rewrap-vault <dir>       Re-wrap a Nov-19 v1, v2, or v3 project.vault.keys.json in <dir>
#                              (prompts interactively for passphrase; verifies round-trip before replacing)
#   --target-format <v1|v3>    Target format for --rewrap-vault (default: v1; use v3 to bridge Nov-19 v1
#                              vaults for v0.29 unlock + inner project.db migration before final v1 cutover)
#   --passphrase-fd <fd>       Read vault passphrase from file descriptor <fd> (for scripted tests)
#   --recovery-fd <fd>         Optional existing recovery secret from file descriptor <fd>;
#                              if omitted, a fresh recovery secret is generated and printed once
#   -h, --help                 Show this help text
#
# Encrypted vault 2-step cutover flow:
#   1. While still on v0.29 with the vault unlocked (`cozy vault unlock` in <project-dir>), run:
#        scripts/migrate-local-to-v1.sh --project <mounted-view-dir> --apply
#      (migrates inner project.db + .vault-machine/objects + .vault-uploads)
#      For Nov-19 v1 vaults, first bridge the keybag to v3 so v0.29 can unlock them:
#        scripts/migrate-local-to-v1.sh --rewrap-vault <project-dir> --target-format v3 --apply
#   2. Lock the vault (`cozy vault lock` in <project-dir>), then re-wrap its keybag to v1:
#        scripts/migrate-local-to-v1.sh --rewrap-vault <project-dir> --apply
set -euo pipefail

APPLY=0
COZY_HOME_DIR="${COZY_HOME:-$HOME/.cozy}"
BACKUP_DIR=""
REWRAP_VAULT_DIR=""
TARGET_FORMAT="v1"
PASSPHRASE_FD=""
RECOVERY_FD=""
EXTRA_TENSORFS_DIRS=()
EXTRA_PROJECT_DIRS=()

usage() {
  sed -n '2,33p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
  case "$1" in
    --apply)
      APPLY=1
      shift
      ;;
    --cozy-home)
      COZY_HOME_DIR="${2:?missing value for --cozy-home}"
      shift 2
      ;;
    --tensorfs-dir)
      EXTRA_TENSORFS_DIRS+=("${2:?missing value for --tensorfs-dir}")
      shift 2
      ;;
    --project)
      EXTRA_PROJECT_DIRS+=("${2:?missing value for --project}")
      shift 2
      ;;
    --backup-dir)
      BACKUP_DIR="${2:?missing value for --backup-dir}"
      shift 2
      ;;
    --rewrap-vault)
      REWRAP_VAULT_DIR="${2:?missing value for --rewrap-vault}"
      shift 2
      ;;
    --target-format)
      TARGET_FORMAT="${2:?missing value for --target-format}"
      case "$TARGET_FORMAT" in
        v1|v3) ;;
        *)
          echo "error: --target-format must be 'v1' or 'v3' (got: ${TARGET_FORMAT})" >&2
          exit 2
          ;;
      esac
      shift 2
      ;;
    --passphrase-fd)
      PASSPHRASE_FD="${2:?missing value for --passphrase-fd}"
      shift 2
      ;;
    --recovery-fd)
      RECOVERY_FD="${2:?missing value for --recovery-fd}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
if [ -z "$BACKUP_DIR" ]; then
  BACKUP_DIR="${COZY_HOME_DIR}/backups/pre-v1-${TIMESTAMP}"
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "error: python3 is required" >&2
  exit 1
fi

run_vault_rewrap() {
  local project_dir="$1"
  local keybag_path="${project_dir}/project.vault.keys.json"
  if [ ! -f "$keybag_path" ]; then
    echo "error: keybag not found at ${keybag_path}" >&2
    exit 1
  fi

  local py_cmd=(python3)
  if ! python3 -c "import argon2, cryptography" >/dev/null 2>&1; then
    if command -v uv >/dev/null 2>&1; then
      py_cmd=(uv run --no-project --quiet --with argon2-cffi --with cryptography python3)
    else
      echo "error: --rewrap-vault requires Python packages 'argon2-cffi' and 'cryptography' (or 'uv' on PATH)" >&2
      exit 1
    fi
  fi

  "${py_cmd[@]}" - "$keybag_path" "$APPLY" "$TIMESTAMP" "$PASSPHRASE_FD" "$RECOVERY_FD" "$TARGET_FORMAT" <<'PYEOF'
import base64
import getpass
import hashlib
import json
import os
import secrets
import shutil
import sys
from pathlib import Path

from argon2.low_level import Type as Argon2Type, hash_secret_raw
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

keybag_path = Path(sys.argv[1])
apply_mode = sys.argv[2] == "1"
timestamp = sys.argv[3]
passphrase_fd = sys.argv[4]
recovery_fd = sys.argv[5]
target_format = sys.argv[6]

ENVELOPE_SUITE = "argon2id-v19-aes256gcm-v1"
KDF_MEMORY_KIB = 256 * 1024
KDF_ITERATIONS = 3
KDF_MAX_LANES = 8
RECOVERY_PREFIX = "cozy1"


def read_fd_secret(fd_str: str) -> str:
    fd = int(fd_str)
    with os.fdopen(os.dup(fd), "r", encoding="utf-8") as fh:
        return fh.read().rstrip("\r\n")


def key_fingerprint(tag: bytes, secret_str: str) -> str:
    h = hashlib.sha256()
    h.update(tag)
    h.update(secret_str.encode("utf-8"))
    return h.hexdigest()


def recovery_checksum(raw: bytes) -> str:
    h = hashlib.sha256()
    h.update(b"cozy-project-recovery-v1\0")
    h.update(raw)
    return h.digest()[:4].hex()


def format_recovery(raw: bytes) -> str:
    encoded = raw.hex()
    groups = [encoded[i : i + 8] for i in range(0, len(encoded), 8)]
    return f"{RECOVERY_PREFIX}-" + "-".join(groups) + f"-{recovery_checksum(raw)}"


def parse_recovery(value: str) -> str:
    compact = "".join(ch.lower() for ch in value if not ch.isspace() and ch != "-")
    if not compact.startswith(RECOVERY_PREFIX):
        raise ValueError("recovery secret missing 'cozy1' prefix")
    body = compact[len(RECOVERY_PREFIX) :]
    if len(body) != 72:
        raise ValueError("recovery secret has invalid length")
    raw = bytes.fromhex(body[:64])
    if len(raw) != 32 or body[64:] != recovery_checksum(raw):
        raise ValueError("recovery secret checksum mismatch")
    return format_recovery(raw)


def build_aad(fmt: int, project_id: str, generation: int, key_id: str, slot: str, env: dict) -> bytes:
    kdf = env.get("kdf", "")
    if kdf == "":
        arr = [fmt, ENVELOPE_SUITE, project_id, generation, key_id, slot, env["memory_kib"], env["iterations"], env["lanes"]]
    else:
        arr = [fmt, ENVELOPE_SUITE, project_id, generation, key_id, slot, kdf, env["memory_kib"], env["iterations"], env["lanes"]]
    return json.dumps(arr, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def derive_key(env: dict, credential: str, salt: bytes, recovery_info: bytes) -> bytes:
    if env.get("kdf") == "hkdf-sha256":
        return HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            info=recovery_info,
        ).derive(credential.encode("utf-8"))
    return hash_secret_raw(
        secret=credential.encode("utf-8"),
        salt=salt,
        time_cost=int(env["iterations"]),
        memory_cost=int(env["memory_kib"]),
        parallelism=int(env["lanes"]),
        hash_len=32,
        type=Argon2Type.ID,
        version=19,
    )


def unwrap_envelope(doc: dict, slot: str, credential: str, recovery_info: bytes) -> dict:
    env = doc[f"{slot}_envelope"]
    salt = bytes.fromhex(env["salt"])
    nonce = bytes.fromhex(env["nonce"])
    ct = base64.b64decode(env["ciphertext"])
    aad = build_aad(doc["format_version"], doc["project_id"], doc["generation"], doc["key_id"], slot, env)
    key = derive_key(env, credential, salt, recovery_info)
    pt = AESGCM(key).decrypt(nonce, ct, aad)
    return json.loads(pt.decode("utf-8"))


def wrap_envelope(
    target_fmt: int,
    doc_meta: dict,
    slot: str,
    payload_bytes: bytes,
    credential: str,
    lanes: int,
    recovery_info: bytes,
) -> dict:
    salt = secrets.token_bytes(32)
    nonce = secrets.token_bytes(12)
    if slot == "recovery":
        env = {"kdf": "hkdf-sha256", "memory_kib": 0, "iterations": 0, "lanes": 0}
    else:
        env = {"kdf": "argon2id", "memory_kib": KDF_MEMORY_KIB, "iterations": KDF_ITERATIONS, "lanes": lanes}
    key = derive_key(env, credential, salt, recovery_info)
    aad = build_aad(target_fmt, doc_meta["project_id"], doc_meta["generation"], doc_meta["key_id"], slot, env)
    ct = AESGCM(key).encrypt(nonce, payload_bytes, aad)
    return {
        "kdf": env["kdf"],
        "memory_kib": env["memory_kib"],
        "iterations": env["iterations"],
        "lanes": env["lanes"],
        "salt": salt.hex(),
        "nonce": nonce.hex(),
        "ciphertext": base64.b64encode(ct).decode("ascii"),
    }


if target_format == "v1":
    target_fmt = 1
    target_payload_ver = 1
    target_key_tag = b"cozy-project-vault-key-v1\0"
    target_recovery_info = b"cozy-project-vault-recovery-v1"
elif target_format == "v3":
    target_fmt = 3
    target_payload_ver = 2
    target_key_tag = b"cozy-project-vault-key-v2\0"
    target_recovery_info = b"cozy-project-vault-recovery-v3"
else:
    print(f"[error] unsupported target format: {target_format!r} (expected v1 or v3)", file=sys.stderr)
    sys.exit(2)

raw = keybag_path.read_bytes()
doc = json.loads(raw.decode("utf-8"))
fmt = doc.get("format_version")
suite = doc.get("envelope_suite")
pass_env = doc.get("passphrase_envelope")
rec_env = doc.get("recovery_envelope")
has_pass_argon2 = isinstance(pass_env, dict) and pass_env.get("kdf") == "argon2id"
has_rec_hkdf = isinstance(rec_env, dict) and rec_env.get("kdf") == "hkdf-sha256"

if target_fmt == 1 and fmt == 1 and suite == ENVELOPE_SUITE and has_pass_argon2 and has_rec_hkdf:
    print(f"[ok] {keybag_path} is already v1 (project_id={doc.get('project_id')}, generation={doc.get('generation')})")
    sys.exit(0)

if target_fmt == 3 and fmt == 3 and suite == ENVELOPE_SUITE and has_pass_argon2 and has_rec_hkdf:
    print(f"[ok] {keybag_path} is already v3 (project_id={doc.get('project_id')}, generation={doc.get('generation')})")
    sys.exit(0)

supported_input = (
    suite == ENVELOPE_SUITE
    and isinstance(pass_env, dict)
    and (
        (fmt == 1 and has_pass_argon2)
        or fmt in (2, 3)
    )
)
if not supported_input:
    print(
        f"[error] {keybag_path} has unsupported format_version={fmt!r}, envelope_suite={suite!r} "
        f"(expected Nov-19 v1 with argon2id, v2, or v3)",
        file=sys.stderr,
    )
    sys.exit(1)

backup_tag = "v1-nov19" if fmt == 1 else f"v{fmt}"
src_label = f"Nov-19 v1 ({'with' if isinstance(rec_env, dict) else 'without'} recovery_envelope)" if fmt == 1 else f"v{fmt}"

if not apply_mode:
    print(f"[dry-run] would re-wrap {src_label} keybag -> {target_format}: {keybag_path} (project_id={doc['project_id']}, generation={doc['generation']})")
    print(f"[dry-run] backup would be written to {keybag_path}.{backup_tag}.bak (mode 0600)")
    sys.exit(0)

if passphrase_fd:
    passphrase = read_fd_secret(passphrase_fd)
else:
    passphrase = getpass.getpass(f"Passphrase for {keybag_path} ({doc['project_id']}): ")
if not passphrase:
    print("[error] passphrase must not be empty", file=sys.stderr)
    sys.exit(1)

src_recovery_info = b"cozy-project-vault-recovery-v1" if fmt == 1 else b"cozy-project-vault-recovery-v3"
try:
    payload = unwrap_envelope(doc, "passphrase", passphrase, src_recovery_info)
except Exception as exc:
    print(f"[error] failed to unlock {src_label} keybag with provided passphrase: {exc}", file=sys.stderr)
    sys.exit(1)

secret_val = payload.get("secret", "")
payload_ver = payload.get("format_version", payload.get("version"))
if fmt == 1:
    valid_ver = payload_ver in (1, 2)
    valid_key_id = doc.get("key_id") in (
        key_fingerprint(b"cozy-project-vault-key-v1\0", secret_val),
        key_fingerprint(b"cozy-project-vault-key-v2\0", secret_val),
    )
else:
    valid_ver = payload_ver == 2
    valid_key_id = doc.get("key_id") == key_fingerprint(b"cozy-project-vault-key-v2\0", secret_val)

if (
    not valid_ver
    or payload.get("project_id") != doc["project_id"]
    or payload.get("generation") != doc["generation"]
    or len(secret_val) != 43
    or not valid_key_id
):
    print(f"[error] decrypted {src_label} payload failed integrity checks", file=sys.stderr)
    sys.exit(1)

generated_new_recovery = False
if recovery_fd:
    recovery_secret = parse_recovery(read_fd_secret(recovery_fd))
else:
    recovery_secret = format_recovery(secrets.token_bytes(32))
    generated_new_recovery = True

new_key_id = key_fingerprint(target_key_tag, secret_val)
new_payload = {
    "format_version": target_payload_ver,
    "project_id": doc["project_id"],
    "generation": doc["generation"],
    "secret": secret_val,
}
new_payload_bytes = json.dumps(new_payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

lanes = max(1, min(os.cpu_count() or 1, KDF_MAX_LANES))
new_doc = {
    "format_version": target_fmt,
    "envelope_suite": ENVELOPE_SUITE,
    "project_id": doc["project_id"],
    "generation": doc["generation"],
    "key_id": new_key_id,
}
if doc.get("code"):
    new_doc["code"] = doc["code"]
new_doc["passphrase_envelope"] = wrap_envelope(target_fmt, new_doc, "passphrase", new_payload_bytes, passphrase, lanes, target_recovery_info)
new_doc["recovery_envelope"] = wrap_envelope(target_fmt, new_doc, "recovery", new_payload_bytes, recovery_secret, lanes, target_recovery_info)

# Round-trip verify BOTH envelopes before touching disk.
for slot, cred in [("passphrase", passphrase), ("recovery", recovery_secret)]:
    opened = unwrap_envelope(new_doc, slot, cred, target_recovery_info)
    if opened != new_payload:
        print(f"[error] round-trip verification failed for {slot} slot; refusing to write", file=sys.stderr)
        sys.exit(1)

backup_path = keybag_path.with_name(f"{keybag_path.name}.{backup_tag}.bak")
if backup_path.exists():
    backup_path = keybag_path.with_name(f"{keybag_path.name}.{backup_tag}.{timestamp}.bak")
shutil.copy2(keybag_path, backup_path)
os.chmod(backup_path, 0o600)

tmp_path = keybag_path.with_name(f".{keybag_path.name}.{target_format}.tmp.{os.getpid()}")
out_bytes = (json.dumps(new_doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
try:
    os.write(fd, out_bytes)
    os.fsync(fd)
finally:
    os.close(fd)
os.replace(tmp_path, keybag_path)
os.chmod(keybag_path, 0o600)

print(f"[migrated] {keybag_path}: {src_label} -> {target_format} (round-trip verified; backup at {backup_path})")
if generated_new_recovery:
    print("")
    print(f"IMPORTANT: Save this new {target_format} recovery secret in a safe place (shown once):")
    print(f"  {recovery_secret}")
PYEOF
}

if [ -n "$REWRAP_VAULT_DIR" ]; then
  run_vault_rewrap "$REWRAP_VAULT_DIR"
  exit 0
fi

# Collect candidate TensorFS store directories.
TENSORFS_CANDIDATES=()
if [ -n "${TENSORFS_HOME:-}" ]; then
  TENSORFS_CANDIDATES+=("$TENSORFS_HOME")
fi
TENSORFS_CANDIDATES+=(
  "${HOME}/.cache/tensorfs"
  "${HOME}/.tensorfs"
  "${COZY_HOME_DIR}/tensorfs"
  "${COZY_HOME_DIR}/machine/var/lib/tensorfs"
)
if [ ${#EXTRA_TENSORFS_DIRS[@]} -gt 0 ]; then
  TENSORFS_CANDIDATES+=("${EXTRA_TENSORFS_DIRS[@]}")
fi

python3 - "$APPLY" "$COZY_HOME_DIR" "$BACKUP_DIR" "$TIMESTAMP" \
  "$(printf '%s\n' "${TENSORFS_CANDIDATES[@]}")" \
  "$(printf '%s\n' "${EXTRA_PROJECT_DIRS[@]+"${EXTRA_PROJECT_DIRS[@]}"}")" <<'PYEOF'
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import time
import urllib.parse
from pathlib import Path

apply_mode = sys.argv[1] == "1"
cozy_home = Path(sys.argv[2]).expanduser()
backup_root = Path(sys.argv[3]).expanduser()
timestamp = sys.argv[4]
tensorfs_raw = [line for line in sys.argv[5].splitlines() if line.strip()]
extra_projects_raw = [line for line in sys.argv[6].splitlines() if line.strip()]

mode_label = "APPLY" if apply_mode else "DRY-RUN"
print(f"=== Cozy local format migration to v1 ({mode_label}) ===")
print(f"cozy_home:  {cozy_home}")
if apply_mode:
    print(f"backup_dir: {backup_root}")
else:
    print(f"backup_dir: {backup_root} (created on --apply)")
print("")

changes = 0
warnings = 0


def ensure_backup_dir() -> None:
    backup_root.mkdir(parents=True, exist_ok=True)
    os.chmod(backup_root, 0o700)


def backup_file(src: Path, rel_name: str) -> Path:
    ensure_backup_dir()
    dst = backup_root / rel_name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def sqlite_connect_ro(path: Path) -> sqlite3.Connection:
    quoted = urllib.parse.quote(str(path), safe="/:")
    return sqlite3.connect(f"file:{quoted}?mode=ro", uri=True)


def path_tag(path: Path) -> str:
    return hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:8]


def backup_sqlite(src: Path, rel_name: str) -> Path:
    ensure_backup_dir()
    dst = backup_root / rel_name
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_conn = sqlite_connect_ro(src)
    try:
        dst_conn = sqlite3.connect(dst)
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
    finally:
        src_conn.close()
    return dst


def atomic_write(path: Path, data: bytes, mode: int) -> None:
    tmp = path.with_name(f".{path.name}.migrate.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    os.chmod(path, mode)


def table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = ?)",
        (table,),
    ).fetchone()
    return bool(row and row[0])


def column_exists(conn: sqlite3.Connection, table: str, col: str) -> bool:
    rows = conn.execute(f"PRAGMA table_info('{table}')").fetchall()
    return any(r[1] == col for r in rows)


# 1. TensorFS store format record (`tensorfs.store/3` -> `tensorfs.store/1`, blobs untouched).
seen_tfs: set[str] = set()


def migrate_tensorfs_store(store_dir: Path) -> None:
    global changes, warnings
    store_dir = store_dir.expanduser()
    try:
        key = str(store_dir.resolve())
    except OSError:
        key = str(store_dir)
    if key in seen_tfs:
        return
    seen_tfs.add(key)
    fmt_file = store_dir / "format"
    try:
        has_fmt = fmt_file.is_file()
    except OSError as exc:
        print(f"[skip] unreadable mountpoint/path {fmt_file}: {exc}")
        warnings += 1
        return
    if not has_fmt:
        return
    try:
        doc = json.loads(fmt_file.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[warn] tensorfs format unreadable at {fmt_file}: {exc}")
        warnings += 1
        return
    fmt = doc.get("format")
    if fmt == "tensorfs.store/1":
        print(f"[ok] tensorfs store already v1: {fmt_file}")
    elif fmt == "tensorfs.store/3":
        changes += 1
        if apply_mode:
            safe_name = (store_dir.name or "store").replace("/", "_")
            backup_file(fmt_file, f"tensorfs/{safe_name}-{path_tag(store_dir)}-format.json")
            atomic_write(fmt_file, b'{"format":"tensorfs.store/1"}', 0o644)
            print(f"[migrated] tensorfs format tensorfs.store/3 -> tensorfs.store/1: {fmt_file} (blobs untouched)")
        else:
            print(f"[dry-run] would update {fmt_file}: tensorfs.store/3 -> tensorfs.store/1 (blobs untouched)")
    else:
        print(f"[skip] tensorfs format at {fmt_file} is {fmt!r} (expected tensorfs.store/3)")


for raw_dir in tensorfs_raw:
    migrate_tensorfs_store(Path(raw_dir))

# 2. Calcifer `state.db` (user_version 9 -> 1, machines CHECK 'added'->'peer', drop legacy tables).
state_db = cozy_home / "calcifer" / "state.db"
registered_projects: list[Path] = []
if state_db.is_file():
    ro_conn = sqlite_connect_ro(state_db)
    try:
        uv = ro_conn.execute("PRAGMA user_version").fetchone()[0]
        if table_exists(ro_conn, "projects"):
            for (p,) in ro_conn.execute("SELECT path FROM projects").fetchall():
                if p:
                    registered_projects.append(Path(p))
        machines_sql_row = ro_conn.execute(
            "SELECT sql FROM sqlite_schema WHERE type='table' AND name='machines'"
        ).fetchone()
        machines_sql = machines_sql_row[0] if machines_sql_row and machines_sql_row[0] else ""
        has_added_rows = (
            table_exists(ro_conn, "machines")
            and ro_conn.execute("SELECT EXISTS(SELECT 1 FROM machines WHERE kind = 'added')").fetchone()[0]
        )
        needs_machines_rebuild = bool(
            table_exists(ro_conn, "machines")
            and ("'added'" in machines_sql or not column_exists(ro_conn, "machines", "addresses") or not column_exists(ro_conn, "machines", "tier") or has_added_rows)
        )
        has_runs_task = table_exists(ro_conn, "runs") and column_exists(ro_conn, "runs", "task")
    finally:
        ro_conn.close()

    if uv == 1 and has_runs_task and not needs_machines_rebuild:
        print(f"[ok] state.db already v1: {state_db}")
    elif uv == 9:
        changes += 1
        if apply_mode:
            backup_sqlite(state_db, "calcifer/state.db")
            conn = sqlite3.connect(state_db)
            try:
                conn.execute("PRAGMA foreign_keys = OFF;")
                conn.execute("BEGIN IMMEDIATE;")
                if not column_exists(conn, "runs", "task"):
                    conn.execute("ALTER TABLE runs ADD COLUMN task TEXT NOT NULL DEFAULT '';")
                if table_exists(conn, "projects"):
                    if not column_exists(conn, "projects", "code"):
                        conn.execute("ALTER TABLE projects ADD COLUMN code TEXT NOT NULL DEFAULT '';")
                    if not column_exists(conn, "projects", "used_at_ms"):
                        conn.execute("ALTER TABLE projects ADD COLUMN used_at_ms INTEGER NOT NULL DEFAULT 0;")
                    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS projects_code ON projects (code) WHERE code <> '';")
                if needs_machines_rebuild:
                    has_addr = column_exists(conn, "machines", "addresses")
                    has_tier = column_exists(conn, "machines", "tier")
                    addr_expr = "addresses" if has_addr else "'[]'"
                    tier_expr = "tier" if has_tier else "NULL"
                    conn.execute("""
                        CREATE TABLE machines_v1_new (
                            name TEXT PRIMARY KEY,
                            kind TEXT NOT NULL CHECK (kind IN ('local', 'rental', 'peer')),
                            hub TEXT NOT NULL DEFAULT '',
                            rental_id TEXT,
                            worker_id TEXT,
                            address TEXT,
                            pin BLOB,
                            key TEXT NOT NULL,
                            state TEXT NOT NULL CHECK (state IN ('booting', 'ready', 'ended')),
                            served INTEGER NOT NULL DEFAULT 0,
                            reason TEXT,
                            created_at INTEGER NOT NULL,
                            alias TEXT,
                            held TEXT,
                            ended_at INTEGER,
                            addresses TEXT NOT NULL DEFAULT '[]',
                            tier TEXT
                        ) STRICT;
                    """)
                    conn.execute(f"""
                        INSERT INTO machines_v1_new
                            (name, kind, hub, rental_id, worker_id, address, pin, key, state, served,
                             reason, created_at, alias, held, ended_at, addresses, tier)
                        SELECT
                            name,
                            CASE WHEN kind = 'added' THEN 'peer' ELSE kind END,
                            hub, rental_id, worker_id, address, pin, key, state, served,
                            reason, created_at, alias, held, ended_at, {addr_expr}, {tier_expr}
                        FROM machines;
                    """)
                    conn.execute("DROP TABLE machines;")
                    conn.execute("ALTER TABLE machines_v1_new RENAME TO machines;")
                    conn.execute("CREATE UNIQUE INDEX machines_rental ON machines (rental_id) WHERE rental_id IS NOT NULL;")
                    conn.execute("CREATE UNIQUE INDEX machines_alias ON machines (alias) WHERE alias IS NOT NULL;")
                    conn.execute("CREATE INDEX IF NOT EXISTS machines_live ON machines (name) WHERE state <> 'ended';")
                for legacy_tbl in (
                    "lost_before_upgrade",
                    "project_handles",
                    "sessions",
                    "session_codes",
                    "headers",
                    "vault_operations",
                ):
                    conn.execute(f"DROP TABLE IF EXISTS {legacy_tbl};")
                conn.execute("PRAGMA user_version = 1;")
                fk_errors = conn.execute("PRAGMA foreign_key_check;").fetchall()
                if fk_errors:
                    raise RuntimeError(f"foreign_key_check failed: {fk_errors}")
                conn.commit()
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
            print(f"[migrated] state.db user_version 9 -> 1: {state_db}")
        else:
            extra = " + rebuild machines CHECK ('added' -> 'peer')" if needs_machines_rebuild else ""
            print(f"[dry-run] would migrate state.db user_version 9 -> 1{extra}: {state_db}")
    else:
        print(f"[skip] state.db has unexpected user_version={uv} (expected 9): {state_db}")
        warnings += 1
else:
    print(f"[info] no state.db at {state_db}")

# 3. Engine `executions.sqlite3` (`journal_format` -> `'1'`).
exec_dbs = []
machine_dir = cozy_home / "machine"
if machine_dir.is_dir():
    for candidate in sorted(machine_dir.rglob("executions.sqlite3")):
        if candidate.is_file():
            exec_dbs.append(candidate)

for exec_db in exec_dbs:
    ro_conn = sqlite_connect_ro(exec_db)
    try:
        if not table_exists(ro_conn, "machine_metadata"):
            print(f"[skip] executions.sqlite3 lacks machine_metadata: {exec_db}")
            continue
        row = ro_conn.execute("SELECT value FROM machine_metadata WHERE key = 'journal_format'").fetchone()
        cur_fmt = row[0] if row else None
        has_exec_actor = table_exists(ro_conn, "executions") and column_exists(ro_conn, "executions", "actor")
        has_held_used_ms = table_exists(ro_conn, "held_memos") and column_exists(ro_conn, "held_memos", "used_ms")
    finally:
        ro_conn.close()

    if not (has_exec_actor and has_held_used_ms):
        print(f"[skip] executions.sqlite3 is missing required v1 columns (executions.actor={has_exec_actor}, held_memos.used_ms={has_held_used_ms}): {exec_db}")
        warnings += 1
        continue

    if cur_fmt == "1":
        print(f"[ok] executions.sqlite3 already journal_format=1: {exec_db}")
    elif cur_fmt in ("2", "3", "4"):
        changes += 1
        rel = exec_db.relative_to(cozy_home)
        if apply_mode:
            backup_sqlite(exec_db, str(rel))
            conn = sqlite3.connect(exec_db)
            try:
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute("INSERT OR REPLACE INTO machine_metadata(key, value) VALUES('journal_format', '1');")
                for legacy_tbl in ("names", "private_object_uses", "run_times"):
                    conn.execute(f"DROP TABLE IF EXISTS {legacy_tbl};")
                conn.commit()
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
            print(f"[migrated] executions.sqlite3 journal_format {cur_fmt} -> 1: {exec_db}")
        else:
            print(f"[dry-run] would update executions.sqlite3 journal_format {cur_fmt} -> 1: {exec_db}")
    else:
        print(f"[skip] executions.sqlite3 has unexpected journal_format={cur_fmt!r}: {exec_db}")
        warnings += 1

# 4. Project `project.db` files & per-project TensorFS stores (verified v7 -> v1; stale legacy v1 DBs left untouched!).
REQUIRED_PROJECT_TABLES = ("meta", "boxes", "fields", "canvas", "lock_runs", "runs", "project_keys", "crdt_document", "crdt_changes")

project_dirs: list[Path] = []
seen_proj: set[str] = set()


def add_project_dir(p: Path) -> None:
    try:
        key = str(p.resolve())
    except OSError:
        key = str(p)
    if key not in seen_proj:
        seen_proj.add(key)
        project_dirs.append(p)


for p in registered_projects + [Path(x).expanduser() for x in extra_projects_raw]:
    add_project_dir(p)

vault_projects: list[Path] = []
mounted_vault_views: dict[Path, list[Path]] = {}


def migrate_project_dir(target_dir: Path) -> None:
    global changes, warnings
    # Per-project TensorFS stores (`.vault-machine/objects`, `.vault-uploads`).
    migrate_tensorfs_store(target_dir / ".vault-machine" / "objects")
    migrate_tensorfs_store(target_dir / ".vault-uploads")

    proj_db = target_dir / "project.db"
    try:
        has_db = proj_db.is_file()
    except OSError as exc:
        print(f"[skip] unreadable mountpoint/path {proj_db}: {exc}")
        warnings += 1
        return
    if not has_db:
        return
    try:
        ro_conn = sqlite_connect_ro(proj_db)
        try:
            uv = ro_conn.execute("PRAGMA user_version").fetchone()[0]
            has_all_tables = all(table_exists(ro_conn, t) for t in REQUIRED_PROJECT_TABLES)
            has_box_id = table_exists(ro_conn, "boxes") and column_exists(ro_conn, "boxes", "id")
            has_attached = table_exists(ro_conn, "canvas") and column_exists(ro_conn, "canvas", "attached_to")
            has_collapsed = table_exists(ro_conn, "canvas") and column_exists(ro_conn, "canvas", "collapsed")
        finally:
            ro_conn.close()
    except (OSError, sqlite3.Error) as exc:
        print(f"[skip] unreadable project.db {proj_db}: {exc}")
        warnings += 1
        return

    if uv == 1 and has_all_tables and has_box_id and has_attached and has_collapsed:
        print(f"[ok] project.db already v1: {proj_db}")
    elif uv == 1:
        print(f"[skip] stale legacy pre-v0.1 project.db (user_version=1 lacking v1 tables; left untouched): {proj_db}")
        warnings += 1
    elif uv == 7 and has_all_tables and has_box_id:
        changes += 1
        if apply_mode:
            safe_name = (target_dir.name or "project").replace("/", "_")
            backup_sqlite(proj_db, f"projects/{safe_name}-{path_tag(proj_db)}-project.db")
            conn = sqlite3.connect(proj_db)
            try:
                conn.execute("BEGIN IMMEDIATE;")
                if not has_attached:
                    conn.execute("ALTER TABLE canvas ADD COLUMN attached_to TEXT;")
                if not has_collapsed:
                    conn.execute("ALTER TABLE canvas ADD COLUMN collapsed INTEGER NOT NULL DEFAULT 0;")
                conn.execute("PRAGMA user_version = 1;")
                conn.commit()
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
            print(f"[migrated] project.db user_version 7 -> 1: {proj_db}")
        else:
            print(f"[dry-run] would re-stamp verified v7 project.db -> 1: {proj_db}")
    else:
        print(f"[skip] project.db user_version={uv}, has_all_tables={has_all_tables} (not a verified v7 DB): {proj_db}")
        warnings += 1


for proj_dir in project_dirs:
    keybag = proj_dir / "project.vault.keys.json"
    try:
        has_keybag = keybag.is_file()
    except OSError as exc:
        print(f"[skip] unreadable mountpoint/path {proj_dir}: {exc}")
        warnings += 1
        continue
    if has_keybag:
        vault_projects.append(proj_dir)
        # Detect mounted encrypted vault views under `<proj>/.vault-runtime/*/view`.
        runtime_dir = proj_dir / ".vault-runtime"
        views: list[Path] = []
        try:
            has_runtime = runtime_dir.is_dir()
            runtime_children = sorted(runtime_dir.iterdir()) if has_runtime else []
        except OSError as exc:
            print(f"[skip] unreadable mountpoint {runtime_dir}: {exc}")
            warnings += 1
            runtime_children = []
        for child in runtime_children:
            view_dir = child / "view"
            try:
                is_live_view = view_dir.is_dir() and (
                    (view_dir / "project.db").is_file()
                    or (view_dir / ".vault-machine" / "objects" / "format").is_file()
                    or (view_dir / ".vault-uploads" / "format").is_file()
                )
            except OSError as exc:
                print(f"[skip] unreadable mountpoint {view_dir}: {exc}")
                warnings += 1
                continue
            if is_live_view:
                views.append(view_dir)
                migrate_project_dir(view_dir)
        if views:
            mounted_vault_views[proj_dir] = views
    migrate_project_dir(proj_dir)

# 5. `~/.cozy/keys/authorized` -> `~/.cozy/keys/peers.json` (if `peers.json` doesn't exist yet).
auth_file = cozy_home / "keys" / "authorized"
peers_file = cozy_home / "keys" / "peers.json"
if auth_file.is_file():
    if peers_file.is_file():
        print(f"[ok] keys/peers.json already exists: {peers_file}")
    else:
        keys = []
        for raw_line in auth_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if line and line not in keys:
                keys.append(line)
        if keys:
            changes += 1
            now_ms = int(time.time() * 1000)
            entries = [
                {"public_key": k, "name": "", "tier": "compute", "added_at_ms": now_ms}
                for k in keys
            ]
            if apply_mode:
                backup_file(auth_file, "keys/authorized")
                atomic_write(
                    peers_file,
                    (json.dumps(entries, indent=2) + "\n").encode("utf-8"),
                    0o600,
                )
                print(f"[migrated] converted {len(entries)} key(s) from {auth_file} -> {peers_file}")
            else:
                print(f"[dry-run] would convert {len(entries)} key(s) from {auth_file} -> {peers_file}")

if vault_projects:
    print("")
    print("Encrypted vault projects detected:")
    for vp in vault_projects:
        kb = vp / "project.vault.keys.json"
        try:
            doc = json.loads(kb.read_text(encoding="utf-8"))
            ver = doc.get("format_version")
            is_new_v1 = (
                ver == 1
                and doc.get("passphrase_envelope", {}).get("kdf") == "argon2id"
                and doc.get("recovery_envelope", {}).get("kdf") == "hkdf-sha256"
            )
        except Exception:
            ver = "?"
            is_new_v1 = False
        views = mounted_vault_views.get(vp, [])
        if is_new_v1:
            print(f"  [ok] {vp} (keybag already v1 — if created on Nov-19, bridge via --target-format v3 to verify/migrate inner project.db)")
        elif ver == 1:
            print(f"  [action needed] {vp} (Nov-19 v1 keybag missing recovery_envelope — bridge via v3 or re-wrap to v1):")
            print(f"    1. Bridge to v3 for v0.29 unlock: scripts/migrate-local-to-v1.sh --rewrap-vault {vp} --target-format v3 --apply")
            print(f"    2. Unlock (`cozy vault unlock`), migrate inner view (`--project <view> --apply`), lock (`cozy vault lock`), then:")
            print(f"       scripts/migrate-local-to-v1.sh --rewrap-vault {vp} --apply")
        elif views:
            print(f"  [action needed] {vp} (currently v{ver}; mounted view detected at {views[0]}):")
            print(f"    1. After inner view migration above finishes, lock the vault (`cozy vault lock` in {vp}).")
            print(f"    2. Re-wrap keybag: scripts/migrate-local-to-v1.sh --rewrap-vault {vp} --apply")
        else:
            print(f"  [action needed] {vp} (currently v{ver}; vault is locked — follow 2-step cutover):")
            print(f"    1. While still on v0.29, unlock the vault (`cozy vault unlock` in {vp}) and run:")
            print(f"       scripts/migrate-local-to-v1.sh --project <mounted-view-dir> --apply")
            print(f"       (migrates inner project.db, .vault-machine/objects, and .vault-uploads)")
            print(f"    2. Lock the vault (`cozy vault lock` in {vp}), then re-wrap its keybag:")
            print(f"       scripts/migrate-local-to-v1.sh --rewrap-vault {vp} --apply")

print("")
if apply_mode:
    print(f"Done. Applied {changes} migration(s), {warnings} warning(s).")
else:
    print(f"Dry-run complete. {changes} migration(s) planned, {warnings} warning(s). Re-run with --apply to execute.")
PYEOF

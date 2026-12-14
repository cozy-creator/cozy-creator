"""A real CLI stdout reader that is guaranteed to have finished before any write.

Run with a binary path for the offline regression. Add --machines in the
ordinary commands fixture to exercise the exact listing that triggered it.
"""
import argparse
import os
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("cozy", type=Path)
parser.add_argument("--machines", action="store_true")
args = parser.parse_args()
cozy = args.cozy.resolve()


def closed(*words: str) -> None:
    read, write = os.pipe()
    # Unlike a race with head, there is never a reader when the process starts.
    os.close(read)
    try:
        run = subprocess.run([cozy, *words], stdout=write, stderr=subprocess.PIPE, timeout=60)
    finally:
        os.close(write)
    assert run.returncode == 0, (words, run.returncode, run.stderr)
    assert b"panicked" not in run.stderr and b"broken pipe" not in run.stderr.lower(), run.stderr
    print(*words, "closed reader OK")


# A successful ordinary write is a control against skipping output entirely.
control = subprocess.check_output([cozy, "completion", "bash"], timeout=60)
assert control.strip(), "completion produced no shell script"
closed("completion", "bash")
closed("--json", "completion", "bash")
if args.machines:
    for flags in ([], ["--full"], ["--json"], ["--json", "--full"]):
        closed(*flags, "machine", "ls")

# ENOSPC should remain an error. Never substitute a closed pipe for this test.
if Path("/dev/full").is_char_device():
    for words in (("completion", "bash"), ("--json", "completion", "bash")):
        with open("/dev/full", "wb") as out:
            failed = subprocess.run([cozy, *words], stdout=out, stderr=subprocess.PIPE, timeout=60)
        assert failed.returncode == 1, (words, failed.returncode, failed.stderr)
        assert failed.stderr and b"panicked" not in failed.stderr, (words, failed.stderr)
    print("other stdout failures remain visible")

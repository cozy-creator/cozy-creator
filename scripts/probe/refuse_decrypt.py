"""cl-1637, decrypting: a file is copied out of an encrypted project and compared. Before the rest is copied the disk refuses it, and it leaves memory with all that the kernel knew of it. Is the encrypted original deleted for the wrong copy?"""
from refuse import *
import threading
SIZE = 250 << 20
def sound(f):
    with open(f, "wb") as w:
        w.write(b"RIFF" + (SIZE + 36).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little") + (1).to_bytes(2, "little") + (2).to_bytes(2, "little") + (48000).to_bytes(4, "little") + (192000).to_bytes(4, "little") + (4).to_bytes(2, "little") + (16).to_bytes(2, "little") + b"data" + SIZE.to_bytes(4, "little"))
        for _ in range(SIZE >> 20): w.write(os.urandom(1 << 20))
    return sha(f)
def named(f): return re.fullmatch(r"[0-9a-f]{64}", f.name.split(".")[0])
for side in SIDES:
    for n in range(3):
        h, disk, p, root = project(side, f"dec{n}", "encrypted", 6); tag = f"{side}, try {n}"; want = set()
        for i in range(4): f = T / f"in{i}.wav"; want.add(sound(f)); note = T / "put.yaml"; note.write_text(f'snd{i}:\n  kind: audio\n  takes:\n    - file: "{f}"\n'); o = p.cozy("apply", "-f", note, "--json"); o.code and say(o)
        subprocess.run(["sync"]); seen = len(lost()); q = h.popen("vault", "decrypt", "--json", cwd=p.dir); done = None; t = time.time()
        while q.poll() is None and time.time() - t < 200:
            files = [f for d in p.dir.glob(".cozy-vault-stage-*") for f in walk(d, lambda f: named(f) and f.stat().st_size)]
            full = [f for f in files if f.stat().st_size == SIZE + 44]
            if len(files) > len(full) and any(f.suffix == ".wav" for f in full): done = full; break
            time.sleep(0.002)
        pid = h.pid()
        if done:
            os.kill(pid, signal.SIGSTOP); now = [f for d in p.dir.glob(".cozy-vault-stage-*") for f in walk(d, lambda f: named(f) and f.stat().st_size)]
            for f in now:
                if f not in done: fd = os.open(f, os.O_RDONLY); os.fdatasync(fd); os.close(fd)
            disk.set(disk.free(1024)); subprocess.run(["sync"]); disk.set([]); told = lost()[seen:]; [drop() for _ in range(3)]; say(f"  copied and compared: {[f.name[:12] for f in done]}, under way: {[(f.name[:12], f.stat().st_size >> 20) for f in now if f not in done]}; the kernel: {len(told)} lines", told[:2], {i: sudo("find", disk.at, "-xdev", "-inum", i).stdout.strip()[-60:] for i in set(re.findall(r"inode (\d+)", " ".join(told)))}); os.kill(pid, signal.SIGCONT)
        else: told = []
        try: out, err = q.communicate(timeout=240)
        except subprocess.TimeoutExpired: q.kill(); out, err = q.communicate()
        drop(); plain = (p.dir / "project.db").exists(); encrypted = (p.dir / "project.vault.data").exists(); say(f"{tag}: exit {q.returncode}; the project is {'plain' if plain else ''} {'encrypted' if encrypted else ''}", (err or out)[-400:].strip()); check(f"{tag}: a write was refused", told)
        if plain: files = [f for f in walk(p.dir, named) if '.vault-runtime' not in f.parts and f.stat().st_size >= 1 << 20]
        else: u = p.unlock(); say("  unlock:", u.code, (u.err or u.out)[-200:].strip() if u.code else ""); v = p.view(); files = list(walk(v / "files", named)) if v else []
        right, wrong = set(), []
        for f in files:
            try: d = sha(f)
            except OSError as e: d = str(e)
            right.add(d); d == f.name.split(".")[0] or wrong.append(f"{f.name[:12]} {f.stat().st_size} bytes")
        check(f"{tag}: exit {q.returncode}, {'plain' if plain else 'still encrypted'}: {len(want & right)} of the 4 sounds are whole, {len(wrong)} have wrong bytes", want <= right and not wrong, wrong); say("  left beside it:", [f.name for f in p.dir.iterdir()]); o = p.cozy("vault", "decrypt", "--json", timeout=300) if not plain else None; o and say("  asked again:", o.code, (o.err or o.out)[-300:].strip()); o and check(f"{tag}: asked again on the sound disk it decrypts, with all four", o.code == 0 and want <= {sha(f) for f in walk(p.dir / "files", named)}, o); h.kill(); disk.end()
finish()

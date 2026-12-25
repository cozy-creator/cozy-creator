"""cl-1535: what SQLite says of the database of each damaged project of earlier runs (`damaged_runs`), before any Cozy put anything right, and in this run's files its parts decrypted."""
import os
from pathlib import Path
exec((Path(__file__).with_name("enc_known.py")).read_text().split("\nhalves = []")[0])
LOOK = r'''
#include "sqlite3.h"
#include <stdio.h>
#include <string.h>
static void said(void *p, int code, const char *m) { printf("    log %d: %s\n", code, m); }
int main(int n, char **a) { sqlite3 *d; char *e = 0; sqlite3_config(SQLITE_CONFIG_LOG, said, 0); int r = sqlite3_open_v2(a[1], &d, strcmp(a[2], "ro") ? SQLITE_OPEN_READWRITE : SQLITE_OPEN_READONLY, 0); printf("  %s open %d\n", a[2], r);
for (int i = 0; i < 2; i++) { r = sqlite3_exec(d, "SELECT COUNT(*) FROM sqlite_schema", 0, 0, &e); printf("  %s read %d %d %s\n", a[2], r, sqlite3_extended_errcode(d), e ? e : ""); } sqlite3_close(d); return 0; }
'''
L = T / "look"; L.mkdir(); (L / "look.c").write_text(LOOK); say(subprocess.run("curl -sfL https://static.crates.io/crates/libsqlite3-sys/libsqlite3-sys-0.39.1.crate | tar xz && gcc -O1 -DSQLITE_THREADSAFE=1 -I libsqlite3-sys-0.39.1/sqlite3 look.c libsqlite3-sys-0.39.1/sqlite3/sqlite3.c -o look -lpthread -ldl -lm && ls -la look", shell=True, cwd=L, capture_output=True, text=True, timeout=300))
h.kill(); switch(MINE); h.start(); ran(MINE)
for n, tgz in enumerate(sorted({t.stem: t for t in found}.values())):
    p = there(tgz, f"look{n}"); data = p.dir / "project.vault.data"; sh = lambda c: say("  $", c[:90], subprocess.run(c, shell=True, capture_output=True, text=True, timeout=60)); sh(f"cp -a {data} {T}/was{n}")
    o = p.unlock(); v = p.view(); say(tgz.stem, "unlock", o.code, (o.err or o.out)[-700:].strip() if o.code else ""); say("  after it", sorted((f.name, f.stat().st_size) for f in v.glob("project.db*")), sorted((f.name, f.stat().st_size) for f in data.iterdir() if f.is_file()))
    h.kill(); sh(f"rsync -a --inplace --delete {T}/was{n}/ {data}/"); say("  as it was", sorted((f.name, f.stat().st_size) for f in v.glob("project.db*")), {f: at for f, at in unreadable(v).items() if f.startswith("project.db")})
    for f in sorted(v.glob("project.db*")): (KEEP / f"{tgz.stem}.{f.name}").write_bytes(raw(f))
    for how in ("ro", "rw"):
        sh(f"rsync -a --inplace --delete {T}/was{n}/ {data}/"); say(subprocess.run([str(L / "look"), str(v / "project.db"), how], capture_output=True, text=True, timeout=60).stdout); say("  after it", sorted((f.name, f.stat().st_size) for f in v.glob("project.db*")))
    subprocess.run(["fusermount3", "-uz", str(v)], capture_output=True); h.start()
finish()

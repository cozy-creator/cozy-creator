"""running.py <build's program>: as the user whose Cozy it is, since root may not look into other users' programs on a rental. Is every cozy that runs this build?"""
import glob, hashlib, os, sys
def digest(f): return hashlib.sha256(open(f, "rb").read()).hexdigest()
want, n, shut = digest(sys.argv[1]), 0, []
for d in glob.glob("/proc/[0-9]*"):
    try:
        if os.stat(d).st_uid != os.getuid() and "cozy" not in open(d + "/cmdline").read(): continue
        exe = os.readlink(d + "/exe")
        if not os.path.basename(exe).startswith("cozy"): continue
        if digest(d + "/exe") != want: sys.exit(f"WRONG BUILD: {exe}")
        n += 1
    except (FileNotFoundError, ProcessLookupError): pass
    except PermissionError:
        if os.stat(d).st_uid == os.getuid(): shut.append(d[6:])
if not n: sys.exit(f"no Cozy runs, or none that may be looked at: {shut}")
print(f"{n} programs, all this build" + (f"; closed to us: {shut}" if shut else ""))

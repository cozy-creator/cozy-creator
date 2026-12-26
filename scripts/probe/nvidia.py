"""nvidia.py [folder…]: prints each of NVIDIA's CUDA, cuBLAS, NVRTC and cuDNN libraries as a program opens it in one of these folders or a system folder, until it's ended: "<folder>/<file>". It opens none itself. Another program's maps can't be read on a rental."""
import ctypes, os, re, struct, subprocess, sys
OURS = re.compile(r"lib(cudart|cublas|cublasLt|nvrtc|nvrtc-builtins|cudnn\w*)\.so")
known = subprocess.run(["/sbin/ldconfig", "-p"], capture_output=True, text=True).stdout
system = {os.path.dirname(os.path.realpath(l.split("=> ")[1])) for l in known.splitlines() if "=> " in l and OURS.match(l.strip())}
c = ctypes.CDLL(None); fd = c.inotify_init1(0)
at = {c.inotify_add_watch(fd, os.path.realpath(d).encode(), 0x20): os.path.realpath(d) for d in (*sys.argv[1:], *system, "/usr/local/cuda/lib64", "/usr/local/lib/cozy/strassen") if os.path.isdir(d)}
print("watching", *sorted(at.values()), flush=True)
while True:
    b = os.read(fd, 1 << 16); i = 0
    while i < len(b):
        w, _, _, n = struct.unpack_from("iIII", b, i); name = b[i + 16:i + 16 + n].split(b"\0")[0].decode(); i += 16 + n
        if OURS.match(name): print(f"{at[w]}/{name}", flush=True)

"""cl-1762: `cozy run` as a person sees it in their terminal, the first time: asked once, answered with Enter."""
import pty, signal, select, struct, fcntl, termios
from floor_page import *
h = Home("home", os.environ["COZY_MINE"]); vol = Vol(T / "disk", 500); h.cozy("config", "set", "machine.store", vol.at / "store"); vol.leave(300); h.start(); pr = Project(h, "harbour", True); pr.cozy("machine", "use", "local")
env = {k: v for k, v in h.env().items() if not k.startswith("COZY_")}; env.update(TERM="xterm", COLUMNS="100"); bin = T / "bin"; bin.mkdir(); (bin / "cozy").symlink_to(h.binary)
pid, fd = pty.fork()
if pid == 0: os.chdir(pr.dir); os.execve(str(bin / "cozy"), ["cozy", "run", "flux.3-klein/image", "prompt=a wooden boat", "--no-enhance"], env)
fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0)); got, answered, t = b"", False, time.time()
while time.time() - t < 90:
    if select.select([fd], [], [], .5)[0]:
        try: got += os.read(fd, 65536)
        except OSError: break
    if not answered and b"another figure" in got: time.sleep(1); os.write(fd, b"\r"); answered = True; say("answered with Enter")
    if answered and time.time() - t > 60: break
print("RAW", repr(got[:6000].decode(errors="replace"))); say("budget", h.cozy("config", "get", "machine.models_budget").out.strip()); os.kill(pid, signal.SIGINT); time.sleep(1); h.kill()
check("it asks once and goes on", answered and "100" in h.cozy("config", "get", "machine.models_budget").out)
finish()

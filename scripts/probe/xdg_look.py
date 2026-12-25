"""A shell without XDG_RUNTIME_DIR (cron, `sudo -u`, some ssh) on a computer with systemd: does `cozy` find the Calcifer that it starts?"""
import os, subprocess, time
cozy = os.environ["COZY_RC"]
def sh(line, **env):
    e = {k: v for k, v in os.environ.items() if k not in ("XDG_RUNTIME_DIR", "COZY_HOME")} | env; t = time.time()
    p = subprocess.run(["bash", "-c", line], env=e, capture_output=True, text=True); print(f"\n#### {env} {line}\nexit {p.returncode} after {time.time() - t:.1f} s\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}", flush=True)
right = dict(XDG_RUNTIME_DIR=f"/run/user/{os.getuid()}")
sh("grep XDG /etc/environment; id -u; ls -ld /run/user/*; systemctl --user show-environment | grep XDG", **right)
sh(f"timeout 60 {cozy} new ~/p1 --unencrypted --no-open --json", **right)
look = "ls -la ~/.cozy/run /run/user/*/cozy; ps -eo pid,args | grep '[c]alcifer'"
sh(look, **right); sh("systemctl --user stop cozy-calcifer.service; sleep 2", **right)
sh(f"timeout 60 {cozy} new ~/p2 --unencrypted --no-open --json"); sh(look, **right)

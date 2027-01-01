"""sampler.py <the maker's code>: its UniPC over 100 steps with a velocity that curves, for a few numbers."""
import sys, types, importlib.util, torch, math
sys.path.insert(0, sys.argv[1])
src = open(sys.argv[1] + "/inference/pipeline/sampler.py").read(); i = src.index("class FlowUniPCMultistepScheduler")
g = {}; exec("import math\nfrom typing import *\nimport numpy as np\nimport torch\nfrom diffusers.configuration_utils import ConfigMixin, register_to_config\nfrom diffusers.schedulers.scheduling_utils import KarrasDiffusionSchedulers, SchedulerMixin, SchedulerOutput\nfrom diffusers.utils import deprecate, is_scipy_available\n" + src[i:], g)
s = g["FlowUniPCMultistepScheduler"](); s.set_timesteps(100, device="cpu", shift=7.0)
x = torch.tensor([-1.7, -0.6, 0.05, 0.4, 1.1, 2.3], dtype=torch.float32)[None]; kept = {}
for n, t in enumerate(s.timesteps):
    told = float(t) / 1000; v = torch.sin(2 * x) + 0.5 * torch.cos(3 * x * told) - 0.3 * x
    x = s.step(v, t, x, return_dict=False)[0]
    if n in (0, 1, 2, 10, 50, 97, 98, 99): kept[n] = [round(float(a), 6) for a in x[0]]
for n, a in kept.items(): print("WANT", n, a)

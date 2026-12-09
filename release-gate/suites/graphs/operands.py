"""Suite graphs' `graphs-operands` (var-034, var-039), run as root on the pod with an executor environment's Python:
the machine's own torch, Runtime and TensorFS. A package can't run this: the package contract refuses `import tensorfs`
and CUDA graphs.

    python operands.py <device> <case>

Cases:
  outputs   records `a + b` under `vt.graph`, drops the output, keeps operands, empties cache, replays raw
  operands  drops the operands, keeps the output, empties cache, replays raw: refuses with var-034's line
  escape    var-039 invariants: (1) a live eager block is never reused/overwritten across empty_cache + pressure,
            (2) `vt.pool_capture_live` detects an escaped capture-pool tensor and clears to (0, 0) once freed,
            (3) `cozy_runtime.graphs` preserves a nested mutable cache (clonable & non-clonable outputs) and fails
                loudly on an opaque capture-pool escape.
Prints one JSON line.
"""

import gc
import json
import sys
from typing import cast

import tensorfs
import tensorfs.varena.torch as vt
import torch

device, case = int(sys.argv[1]), sys.argv[2]
REFUSAL = "a tensor this CUDA graph reads was freed"
report: dict[str, object] = {"case": case, "tensorfs": getattr(tensorfs, "__version__", "?")}
try:
    vt.install(device)
    torch.cuda.set_device(device)
    if case == "escape":
        from cozy_runtime import graphs
        from cozy_runtime.author._context import Device, place

        # Standalone operands.py runs outside Executor, so place the CUDA device explicitly;
        # otherwise cozy_runtime.graphs bypasses every call with guard="off CUDA".
        place(Device("cuda", device))

        # (1) Live eager working tensor is never reused or overwritten across empty_cache + allocations.
        kept = torch.arange(1 << 20, dtype=torch.float32, device="cuda")
        expected = kept.clone()
        scratch = [torch.full((1 << 20,), 7.0, device="cuda") for _ in range(4)]
        scratch.clear()
        gc.collect()
        torch.cuda.empty_cache()
        churn = [torch.full((1 << 20,), -3.0, device="cuda") for _ in range(4)]
        torch.cuda.synchronize()
        eager_ok = bool(torch.equal(kept, expected))
        del churn, kept, expected

        # (2) varena `pool_capture_live` detects an escaped capture-pool tensor and clears once freed.
        pool = cast(vt.PoolId, tuple(torch.cuda.graph_pool_handle()))
        escaped: list[torch.Tensor] = []
        base = torch.ones((1 << 18,), device="cuda")
        _ = base + 1.0
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with vt.graph(graph, pool=pool, reserve_bytes=16 << 20):
            escaped.append(base + 1.0)
        graph.reset()
        live_during = vt.pool_capture_live(pool, (), device)
        escaped.clear()
        gc.collect()
        live_after = vt.pool_capture_live(pool, (), device)
        vt.pool_close(pool, device)
        pool_live_ok = live_during[0] >= 1 and live_during[1] > 0 and live_after == (0, 0)

        # (3) cozy_runtime.graphs preserves a nested mutable cache (clonable & non-clonable outputs)
        # and fails loudly on an opaque capture-pool escape. Standalone graphs.install has no
        # execution.catch wrapper, so each forward reports a working peak via graphs.passed_at to
        # arm call 1 for capture just like a real placed component pass.
        class _Layer:
            def __init__(self, t: torch.Tensor) -> None:
                self.keys = t

        class _Cache:
            def __init__(self, t: torch.Tensor) -> None:
                self.layers = [_Layer(t)]

        class _CachedNet(torch.nn.Module):
            def forward(self, x: torch.Tensor, cache: _Cache) -> torch.Tensor:
                cache.layers[0].keys = torch.cat([cache.layers[0].keys, x], dim=0)
                if not torch.cuda.is_current_stream_capturing():
                    graphs.passed_at(0.1, 1 << 20)
                return cache.layers[0].keys.sum()

        net = _CachedNet()
        graphs.install(torch, object(), {"net": net})
        cache = _Cache(torch.ones((4, 16), device="cuda"))
        outs: list[float] = []
        with torch.inference_mode():
            for step in range(4):
                outs.append(float(net(torch.ones((1, 16), device="cuda"), cache).item()))
        # Prompt rows (0..4) must stay 1.0, never zeroed by an aborted capture, and the call
        # must actually enter graphs (never silently bypassed via guard="off CUDA").
        net_desc = graphs.describe(net)
        net_calls = cast(dict[str, int], net_desc.get("calls", {}))
        nested_ok = (
            outs == [80.0, 96.0, 112.0, 128.0]
            and bool(torch.all(cache.layers[0].keys[:4] == 1.0))
            and "guard" not in net_calls
            and net_desc.get("capture_attempts") == 0
        )
        graphs.release(torch, net)

        class _WrappedOut:
            def __init__(self, y: torch.Tensor) -> None:
                self.y = y

        class _NonClonableNet(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> _WrappedOut:
                if not torch.cuda.is_current_stream_capturing():
                    graphs.passed_at(0.1, 1 << 20)
                return _WrappedOut(x + 1.0)

        nc_net = _NonClonableNet()
        graphs.install(torch, object(), {"nc_net": nc_net})
        with torch.inference_mode():
            x_nc = torch.ones((16,), device="cuda")
            _ = nc_net(x_nc)
            _ = nc_net(x_nc)
        nc_desc = graphs.describe(nc_net)
        nc_calls = cast(dict[str, int], nc_desc.get("calls", {}))
        nc_why = cast(dict[str, str], nc_desc.get("why", {}))
        nonclonable_ok = (
            "guard" not in nc_calls
            and nc_desc.get("capture_attempts") == 0
            and any("output is not a tensor tree" in reason for reason in nc_why.values())
        )
        graphs.release(torch, nc_net)

        stashed: list[torch.Tensor] = []

        class _OpaqueEscapeNet(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                y = x + 1.0
                # Overwrites a module-external global cache with a newly allocated tensor every
                # call: inside CUDA graph capture this escapes an uninitialized pool tensor.
                stashed[:] = [y.clone()]
                if not torch.cuda.is_current_stream_capturing():
                    graphs.passed_at(0.1, 1 << 20)
                return y

        escape_net = _OpaqueEscapeNet()
        graphs.install(torch, object(), {"escape_net": escape_net})
        escape_refused = ""
        try:
            with torch.inference_mode():
                x = torch.ones((16,), device="cuda")
                _ = escape_net(x)
                _ = escape_net(x)
        except RuntimeError as exc:
            escape_refused = str(exc).splitlines()[0][:300]
        finally:
            stashed.clear()
            gc.collect()
            graphs.release(torch, escape_net)

        report.update(
            eager_ok=eager_ok,
            pool_live_ok=pool_live_ok,
            live_during=list(live_during),
            live_after=list(live_after),
            nested_ok=nested_ok,
            nonclonable_ok=nonclonable_ok,
            outs=outs,
            escape_refused=escape_refused,
        )
        print(json.dumps(report), flush=True)
        sys.exit(0)

    n = 64 << 20
    operands = [torch.full((n,), 1.0, device="cuda"), torch.full((n,), 2.0, device="cuda")]

    def call() -> torch.Tensor:
        return torch.add(operands[0], operands[1])

    call()  # its kernels loaded before the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with vt.graph(graph):
        out: torch.Tensor | None = call()
    torch.cuda.synchronize()
    report["operands_known"] = len(getattr(graph, "_varena_operands", ()))
    if case == "operands":
        operands.clear()
    else:
        out = None
    gc.collect()
    torch.cuda.synchronize()
    before = vt.stats(device)["mapped_bytes"]
    torch.cuda.empty_cache()
    report["released_mib"] = (before - vt.stats(device)["mapped_bytes"]) >> 20
    try:
        graph.replay()
        torch.cuda.synchronize()
        report["replayed"] = True
        if out is not None:
            report["value"] = float(out[: 1 << 20].mean())
    except RuntimeError as error:
        said = str(error).splitlines()[0][:300]
        report["refused" if said.startswith(REFUSAL) else "fault"] = said
except Exception as error:  # noqa: BLE001  (the report says what happened)
    report["error"] = f"{type(error).__name__}: {error}"[:400]
print(json.dumps(report), flush=True)

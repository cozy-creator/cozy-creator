# `cozy-sdk` (Pure-Python Workflow SDK)

Zero-dependency, pure-stdlib Python client for Cozy Creator's local Calcifer HTTP/SSE API.
No Rust/C/PyO3 extensions, no PyTorch, no external runtime packages.

## Discovery & Configuration

By default `CozyClient()` discovers the running Calcifer daemon in order:

1. Explicit `base_url` / `token` arguments
2. `$COZY_API_URL` / `$COZY_API_TOKEN` environment variables
3. `$XDG_RUNTIME_DIR/cozy/calcifer.lock.holder` (Linux) or `~/.cozy/run/calcifer.lock.holder` (or `$COZY_HOME/run/calcifer.lock.holder`)

## Quickstart (RAII `ScopedArtifact`, `join_all`, `memo`, `ask_json`, Typed Models)

```python
import cozy

client = cozy.CozyClient()

# Memoize prompt rewriting for FLUX.3 Klein
prompt = client.memo(
    "portrait:rewrite",
    lambda: client.rewrite(
        "Editorial studio portrait in golden hour rim light",
        tool=cozy.models.FLUX_3_KLEIN_IMAGE,
        mode="expand",
        aspect_ratio="16:9",
    ).prompt,
)

# `with` (or `async with`) releases un-persisted intermediate artifacts early on scope exit
# (host always owns final cleanup on crashes, cancels, or traps).
with client.models.flux_3_klein.image(
    {"prompt": prompt, "aspect_ratio": "16:9", "megapixels": 2}
).artifact as draft:
    verdict = client.ask_json(
        "Does this portrait have clean framing and natural lighting?",
        images=[draft],
        schema={
            "type": "object",
            "required": ["passed", "score"],
            "properties": {"passed": {"type": "boolean"}, "score": {"type": "number"}},
        },
    )
    if isinstance(verdict, dict) and verdict.get("passed"):
        with client.models.seedvr2.upscale_image(
            {"image": draft, "resolution": "2160p"}
        ).artifact as final:
            final.download(dest="hero_shot.png")
```

## Running Sandboxed `.wasm` Packages (`cozy:package@0.3.0` on `/v1/runs`)

```python
with client.run_wasm(
    "target/wasm32-wasip2/release/hero_shot_workflow.wasm",
    {"prompt": "Editorial studio portrait"},
) as pkg_run:
    pkg_run.download("hero_shot", dest="hero_shot.png")
```

A package can only call the functions that its description lists: write them as `[[calls]]` in its `cozy.toml` ([example](../../examples/hero-shot-workflow/cozy.toml)) and run `cozy package build` (each belongs to the package's first function, or to the one named as its `caller`), or put a `<name>.interface.json` that lists them beside the `.wasm`. Every other call is refused with `child_undeclared`.

A model that is called from inside a running package gets the prompt exactly as written; nothing rewrites it. MiniMax-H3-Image and P-H3-Image want a full description that also names what is to stay. Without one, a person can vanish from an edit.

## Running Tests

```bash
PYTHONPATH=sdk/python/src python3 -m unittest discover sdk/python/tests
```

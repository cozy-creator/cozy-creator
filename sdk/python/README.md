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
        with client.models.upscale_models.upscale_image(
            {"image": draft, "resolution": "2160p"}
        ).artifact as final:
            final.download(dest="hero_shot.png")
```

## Detached Sandboxed `.wasm` Workflows (`/v1/workflows`)

```python
launched = client.workflows.launch(
    "target/wasm32-wasip2/release/hero_shot_workflow.wasm",
    params={"concept": "Editorial studio portrait"},
)
final_state = client.workflows.watch(launched.id)
client.workflows.download_output(final_state.id, "hero_shot", dest="hero_shot.png")
```

## Running Tests

```bash
PYTHONPATH=sdk/python/src python3 -m unittest discover sdk/python/tests
```

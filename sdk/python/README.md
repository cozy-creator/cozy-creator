# `cozy-sdk` (Pure-Python Workflow SDK)

Zero-dependency, pure-stdlib Python client for Cozy Creator's local Calcifer HTTP/SSE API.
No Rust/C/PyO3 extensions, no PyTorch, no external runtime packages.

## Discovery & Configuration

By default `CozyClient()` discovers the running Calcifer daemon in order:

1. Explicit `base_url` / `token` arguments
2. `$COZY_API_URL` / `$COZY_API_TOKEN` environment variables
3. `$XDG_RUNTIME_DIR/cozy/calcifer.lock.holder` (Linux), `~/.cozy/run/calcifer.lock.holder` (or `$COZY_HOME/run/calcifer.lock.holder`), falling back to legacy `calcifer/calcifer.lock.holder`

TensorHub discovery endpoints (`guide()`, `discover()`, `routing()`) default to `$COZY_HUB_URL`
or `https://tensorhub.com` and never forward the local Calcifer bearer token. Regular runs and
prompt rewrites run inside a Cozy project (`project=...`, `$COZY_PROJECT`, `project_dir=...`, or
the most recent project returned by `GET /v1/projects`).

## Quickstart

```python
import cozy

# Canonical package syntax: `package/function` (first-party) or `org/package/function` (third-party)
draft = cozy.run(
    "qwen-image-2/image",
    prompt="Editorial studio portrait in golden hour rim light",
    stays=True,  # keeps output on the worker GPU for zero-round-trip chaining
)

verdict = cozy.run(
    "qwen4/ask",
    image=draft.artifact,
    prompt="Does this portrait have clean framing and natural lighting?",
    schema={
        "type": "object",
        "required": ["passed", "score"],
        "properties": {"passed": {"type": "boolean"}, "score": {"type": "number"}},
    },
)
print(verdict.json)
cozy.release(draft.artifact)
```

## Running Tests

```bash
python3 -m unittest discover -s sdk/python/tests -v
```

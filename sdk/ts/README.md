# `@cozy-creator/sdk` (Zero-Dependency TypeScript Workflow SDK)

Zero-dependency pure-ESM TypeScript client for Cozy Creator's local Calcifer HTTP/SSE API.
Uses native `fetch` + `ReadableStream` SSE parsing — zero runtime packages, zero native bindings.

## Discovery & Configuration

By default `new CozyClient()` resolves the running Calcifer daemon in order:

1. Explicit `baseUrl` / `token` options
2. `COZY_API_URL` / `COZY_API_TOKEN` environment variables
3. `$XDG_RUNTIME_DIR/cozy/calcifer.lock.holder` (Linux), `~/.cozy/run/calcifer.lock.holder` (or `$COZY_HOME/run/calcifer.lock.holder`), falling back to legacy `calcifer/calcifer.lock.holder`

TensorHub discovery endpoints (`guide()`, `discover()`, `routing()`) default to `$COZY_HUB_URL`
or `https://tensorhub.com` and never forward the local Calcifer bearer token. Regular runs and
prompt rewrites run inside a Cozy project (`project`, `$COZY_PROJECT`, `projectDir`, or the most
recent project returned by `GET /v1/projects`).

## Quickstart

```ts
import { run, release } from "@cozy-creator/sdk";

// Canonical syntax: `package/function` (first-party) or `org/package/function` (third-party)
const draft = await run("qwen-image-2/image", {
  input: { prompt: "Editorial studio portrait in golden hour rim light" },
  stays: true,
});

const verdict = await run("qwen4/ask", {
  input: {
    image: draft.artifact,
    prompt: "Does this portrait have clean framing and natural lighting?",
  },
  schema: {
    type: "object",
    required: ["passed", "score"],
    properties: { passed: { type: "boolean" }, score: { type: "number" } },
  },
});

console.log(verdict.json);
await release(draft.artifact);
```

## Verification

```bash
node --test sdk/ts/tests/client.test.mjs
tsc -p sdk/ts/tsconfig.json --noEmit
```

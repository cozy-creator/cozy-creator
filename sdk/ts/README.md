# `@cozy-creator/sdk` (Zero-Dependency TypeScript Workflow SDK)

Zero-dependency pure-ESM TypeScript client for Cozy Creator's local Calcifer HTTP/SSE API.
Uses native `fetch` + `ReadableStream` SSE parsing — zero runtime packages, zero native bindings.

## Discovery & Configuration

By default `new CozyClient()` resolves the running Calcifer daemon in order:

1. Explicit `baseUrl` / `token` options
2. `COZY_API_URL` / `COZY_API_TOKEN` environment variables
3. `$XDG_RUNTIME_DIR/cozy/calcifer.lock.holder` (Linux) or `~/.cozy/run/calcifer.lock.holder` (or `$COZY_HOME/run/calcifer.lock.holder`)

## Quickstart (RAII `ScopedArtifact`, `joinAll`, `memo`, `askJson`, Typed Models)

```ts
import { CozyClient, MODEL_TARGETS } from "@cozy-creator/sdk";

const cozy = new CozyClient();

// Memoize prompt expansion for FLUX.3 Klein
const prompt = await cozy.memo("portrait:rewrite", async () => {
  const rewritten = await cozy.rewrite("Editorial studio portrait in golden hour rim light", {
    tool: MODEL_TARGETS.flux_3_klein.image,
    mode: "expand",
    aspectRatio: "16:9",
  });
  return rewritten.prompt;
});

// `await using` releases un-persisted intermediate artifacts early on scope exit
// (host always owns final cleanup on crashes, cancels, or traps).
await using draft = (
  await cozy.models.flux_3_klein.image({
    instructions: prompt,
    aspect_ratio: "16:9",
    megapixels: 2,
  })
).artifact;

const verdict = await cozy.askJson<{ passed: boolean; score: number }>({
  images: [draft],
  prompt: "Does this portrait have clean framing and natural lighting?",
  schema: {
    type: "object",
    required: ["passed", "score"],
    properties: { passed: { type: "boolean" }, score: { type: "number" } },
  },
});

if (verdict.passed) {
  await using finalImg = (
    await cozy.models.upscale_models.upscale_image({
      image: draft,
      resolution: "2160p",
    })
  ).artifact;
  await finalImg.download("hero_shot.png");
}
```

## Detached Sandboxed `.wasm` Workflows (`/v1/workflows`)

```ts
const launched = await cozy.workflows.launch({
  wasm: "./target/wasm32-wasip2/release/hero_shot_workflow.wasm",
  params: { concept: "Editorial studio portrait" },
});
const finalState = await cozy.workflows.watch(launched.id);
const bytes = await cozy.workflows.downloadOutput(finalState.id, "hero_shot");
```

## Verification

```bash
tsc -p sdk/ts/tsconfig.json --noEmit
node --test sdk/ts/tests/sdk.test.ts
```

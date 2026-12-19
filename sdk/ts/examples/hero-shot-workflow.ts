/**
 * Hero-shot workflow example using @cozy-creator/sdk (zero runtime dependencies, `cr-405`).
 *
 * Demonstrates:
 * 1. Prefetching downstream models (`PUT /v1/upcoming`)
 * 2. Memoizing prompt rewriting (`memo` + `POST /v1/projects/{id}/rewrite`)
 * 3. Parallel candidate fan-out with `joinAll` + typed `models().flux_3_klein.image(...)`
 * 4. Structured-JSON VLM judging (`askJson<JudgeVerdict>`)
 * 5. Automatic RAII cleanup via `ScopedArtifact` + `await using` (host owns final cleanup)
 * 6. Optional face refinement (`face-identity/refine_faces`) + 4K upscale (`upscale-models/upscale_image`)
 */

import {
  CozyClient,
  MODEL_TARGETS,
  fromFile,
  type FaceIdentityRefineFacesRequest,
  type JsonObject,
} from "../src/index.ts";

interface JudgeVerdict {
  passed: boolean;
  score: number;
  feedback: string;
}

const JUDGE_SCHEMA: JsonObject = {
  type: "object",
  required: ["passed", "score", "feedback"],
  properties: {
    passed: { type: "boolean" },
    score: { type: "number", minimum: 0, maximum: 10 },
    feedback: { type: "string" },
  },
};

export async function generateHeroShot(options: {
  concept: string;
  referenceFacePath?: string;
  outputPath?: string;
  candidates?: number;
  project?: string;
  client?: CozyClient;
}): Promise<string> {
  const client = options.client ?? new CozyClient({ project: options.project });
  const outputPath = options.outputPath ?? "hero_shot.png";
  const candidateCount = Math.max(1, Math.min(8, options.candidates ?? 3));

  await client.prefetch([
    MODEL_TARGETS.flux_3_klein.image,
    MODEL_TARGETS.qwen4.ask,
    MODEL_TARGETS.face_identity.refine_faces,
    MODEL_TARGETS.upscale_models.upscale_image,
  ]);

  const prompt = await client.memo(`hero-shot:rewrite:${options.concept.slice(0, 64)}`, async () => {
    const rewritten = await client.rewrite(options.concept, {
      tool: MODEL_TARGETS.flux_3_klein.image,
      mode: "expand",
      aspectRatio: "16:9",
      project: options.project,
    });
    return rewritten.prompt;
  });

  // Parallel candidate generation via `joinAll`.
  const draftRuns = await client.joinAll(
    Array.from({ length: candidateCount }, (_, idx) => () =>
      client.models.flux_3_klein.image(
        {
          instructions: prompt,
          aspect_ratio: "16:9",
          megapixels: 2,
          seed: 1001 + idx,
        },
        { project: options.project },
      ),
    ),
  );

  // Score each candidate and keep only the highest-scoring draft; losing drafts are released
  // automatically via `await using` when each iteration exits.
  let bestScore = -1;
  let winningRef = draftRuns[0]?.artifact.takeHandle();

  for (const run of draftRuns) {
    await using draft = run.artifact;
    const verdict = await client.askJson<JudgeVerdict>({
      prompt: `Grade this hero shot against brief ${JSON.stringify(options.concept)}. Check framing, lighting, and anatomy.`,
      images: [draft],
      schema: JUDGE_SCHEMA,
      project: options.project,
    });
    if (verdict.score > bestScore) {
      bestScore = verdict.score;
      winningRef = draft.takeHandle();
    }
  }

  if (!winningRef) {
    throw new Error("Hero shot workflow produced no candidate images.");
  }

  let preUpscaleInput = winningRef;
  if (options.referenceFacePath) {
    const refineInput: FaceIdentityRefineFacesRequest = {
      image: winningRef,
      references: [fromFile(options.referenceFacePath)],
    };
    await using refined = (
      await client.models.face_identity.refine_faces(refineInput, {
        project: options.project,
      })
    ).artifact;
    preUpscaleInput = refined.takeHandle();
  }

  await using finalRun = await client.models.upscale_models.upscale_image(
    { image: preUpscaleInput, resolution: "2160p" },
    { project: options.project },
  );
  await finalRun.download({ dest: outputPath });
  return outputPath;
}

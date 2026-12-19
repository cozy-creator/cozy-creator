/**
 * Hero-shot workflow example using @cozy-creator/sdk (zero runtime dependencies).
 *
 * Demonstrates:
 * 1. Prefetching downstream packages (`PUT /v1/upcoming`)
 * 2. Prompt rewriting (`POST /v1/projects/{id}/rewrite`)
 * 3. Generating drafts with `stays: true` (zero-round-trip remote ArtifactRef chaining)
 * 4. Structured-JSON VLM judging (`qwen4/ask` with `schema`) in a retry loop
 * 5. Face refinement (`face-identity/refine_faces`) + final upscaling (`upscale-models/upscale_image`)
 * 6. Releasing intermediate remote artifacts cleanly
 */

import {
  ArtifactRef,
  MODEL_TARGETS,
  fromFile,
  prefetch,
  release,
  rewrite,
  runModel,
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
  maxAttempts?: number;
  project?: string;
}): Promise<string> {
  const outputPath = options.outputPath ?? "hero_shot.png";
  const maxAttempts = options.maxAttempts ?? 3;

  await prefetch([
    MODEL_TARGETS.qwen_image_2.image,
    MODEL_TARGETS.qwen4.ask,
    MODEL_TARGETS.face_identity.refine_faces,
    MODEL_TARGETS.upscale_models.upscale_image,
  ]);

  const rewritten = await rewrite(options.concept, {
    tool: MODEL_TARGETS.qwen_image_2.image,
    mode: "expand",
    aspectRatio: "16:9",
    project: options.project,
  });

  let prompt = rewritten.prompt;
  const remoteArtifacts: ArtifactRef[] = [];

  try {
    let accepted: ArtifactRef | undefined;

    for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
      const draft = await runModel(MODEL_TARGETS.qwen_image_2.image, {
        input: {
          instructions: prompt,
          aspect_ratio: "16:9",
          seed: 1000 + attempt,
        },
        stays: true,
        project: options.project,
      });
      const draftRef = draft.artifact;
      remoteArtifacts.push(draftRef);

      const verdictRun = await runModel<typeof MODEL_TARGETS.qwen4.ask, JudgeVerdict>(
        MODEL_TARGETS.qwen4.ask,
        {
          input: {
            images: [draftRef],
            prompt: `Grade this hero shot against the creative brief: ${JSON.stringify(options.concept)}. Check framing, lighting, and anatomical fidelity.`,
          },
          schema: JUDGE_SCHEMA,
          project: options.project,
        },
      );

      const verdict = verdictRun.json;
      if (verdict.passed) {
        accepted = draftRef;
        break;
      }

      await release(draftRef);
      const idx = remoteArtifacts.indexOf(draftRef);
      if (idx >= 0) {
        remoteArtifacts.splice(idx, 1);
      }
      if (verdict.feedback.trim().length > 0) {
        prompt = `${rewritten.prompt} Fix: ${verdict.feedback.trim()}`;
      }
    }

    if (!accepted) {
      throw new Error(`Hero shot did not pass quality gate after ${maxAttempts} attempts.`);
    }

    const refineInput: FaceIdentityRefineFacesRequest = { image: accepted };
    if (options.referenceFacePath) {
      refineInput.references = [fromFile(options.referenceFacePath)];
    }
    const refined = await runModel(MODEL_TARGETS.face_identity.refine_faces, {
      input: refineInput,
      stays: true,
      project: options.project,
    });
    const refinedRef = refined.artifact;
    remoteArtifacts.push(refinedRef);

    const final = await runModel(MODEL_TARGETS.upscale_models.upscale_image, {
      input: { image: refinedRef, resolution: "2160p" },
      project: options.project,
    });
    await final.download({ dest: outputPath });
    return outputPath;
  } finally {
    for (const ref of remoteArtifacts) {
      await release(ref);
    }
  }
}

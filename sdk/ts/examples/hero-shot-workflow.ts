/**
 * Hero-shot workflow example using @cozy-creator/sdk (zero runtime dependencies).
 *
 * Demonstrates:
 * 1. Prefetching downstream packages (`PUT /v1/upcoming`)
 * 2. Prompt rewriting (`POST /v1/projects/{id}/rewrite`)
 * 3. Generating drafts with `stays: true` (zero-round-trip remote ArtifactRef chaining)
 * 4. Structured-JSON VLM judging (`qwen4/ask` with `schema`) in a retry loop
 * 5. Face refinement (`face-identity/refine_faces`) + final upscaling (`seedvr/upscale`)
 * 6. Releasing intermediate remote artifacts cleanly
 */

import {
  ArtifactRef,
  fromFile,
  prefetch,
  release,
  rewrite,
  run,
  type InputValue,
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
    "qwen-image-2/image",
    "qwen4/ask",
    "face-identity/refine_faces",
    "seedvr/upscale",
  ]);

  const rewritten = await rewrite(options.concept, {
    tool: "qwen-image-2/image",
    mode: "expand",
    aspectRatio: "16:9",
    project: options.project,
  });

  let prompt = rewritten.prompt;
  const remoteArtifacts: ArtifactRef[] = [];

  try {
    let accepted: ArtifactRef | undefined;

    for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
      const draft = await run("qwen-image-2/image", {
        input: {
          prompt,
          aspect_ratio: "16:9",
          seed: 1000 + attempt,
        },
        stays: true,
        project: options.project,
      });
      const draftRef = draft.artifact;
      remoteArtifacts.push(draftRef);

      const verdictRun = await run<JudgeVerdict>("qwen4/ask", {
        input: {
          image: draftRef,
          prompt: `Grade this hero shot against the creative brief: ${JSON.stringify(options.concept)}. Check framing, lighting, and anatomical fidelity.`,
        },
        schema: JUDGE_SCHEMA,
        project: options.project,
      });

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

    const refineInput: Record<string, InputValue> = { image: accepted };
    if (options.referenceFacePath) {
      refineInput.reference_face = fromFile(options.referenceFacePath);
    }
    const refined = await run("face-identity/refine_faces", {
      input: refineInput,
      stays: true,
      project: options.project,
    });
    const refinedRef = refined.artifact;
    remoteArtifacts.push(refinedRef);

    const final = await run("seedvr/upscale", {
      input: { image: refinedRef, scale: 2 },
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

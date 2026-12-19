"""Hero-shot workflow example using the pure-Python Cozy SDK.

Demonstrates:
1. Prefetching downstream packages (`PUT /v1/upcoming`)
2. Prompt rewriting (`POST /v1/projects/{id}/rewrite`)
3. Generating drafts with `stays=True` (zero-round-trip remote ArtifactRef chaining)
4. Structured-JSON VLM judging (`qwen4/ask` with `schema={...}`) in a retry loop
5. Face refinement (`face-identity/refine_faces`) + final upscaling (`upscale-models/upscale_image`)
6. Releasing intermediate remote artifacts cleanly
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cozy

JUDGE_SCHEMA: cozy.JsonObject = {
    "type": "object",
    "required": ["passed", "score", "feedback"],
    "properties": {
        "passed": {"type": "boolean"},
        "score": {"type": "number", "minimum": 0, "maximum": 10},
        "feedback": {"type": "string"},
    },
}


def generate_hero_shot(
    concept: str,
    *,
    reference_face: Path | None = None,
    output_path: Path = Path("hero_shot.png"),
    max_attempts: int = 3,
    project: str | None = None,
) -> Path:
    """Run the full rewrite -> generate -> judge -> refine -> upscale pipeline."""
    # Hint downstream stages so weights warm while generation runs.
    cozy.prefetch(
        [
            cozy.models.QWEN_IMAGE_2_IMAGE,
            cozy.models.QWEN4_ASK,
            cozy.models.FACE_IDENTITY_REFINE_FACES,
            cozy.models.UPSCALE_MODELS_UPSCALE_IMAGE,
        ]
    )

    rewritten = cozy.rewrite(
        concept,
        tool=cozy.models.QWEN_IMAGE_2_IMAGE,
        mode="expand",
        aspect_ratio="16:9",
        project=project,
    )
    prompt = rewritten.prompt
    remote_artifacts: list[cozy.ArtifactRef] = []

    try:
        accepted: cozy.ArtifactRef | None = None
        for attempt in range(1, max_attempts + 1):
            draft_request: cozy.models.QwenImage2ImageRequest = {
                "instructions": prompt,
                "aspect_ratio": "16:9",
                "seed": 1000 + attempt,
            }
            draft = cozy.run(
                cozy.models.QWEN_IMAGE_2_IMAGE,
                draft_request,
                stays=True,
                project=project,
            )
            draft_ref = draft.artifact
            remote_artifacts.append(draft_ref)

            verdict_request: cozy.models.Qwen4AskRequest = {
                "images": [draft_ref],
                "prompt": (
                    "Grade this hero shot against the creative brief: "
                    f"{concept!r}. Check framing, lighting, and anatomical fidelity."
                ),
            }
            verdict_run = cozy.run(
                cozy.models.QWEN4_ASK,
                verdict_request,
                schema=JUDGE_SCHEMA,
                project=project,
            )
            verdict = verdict_run.json
            passed = isinstance(verdict, dict) and bool(verdict.get("passed"))
            feedback = verdict.get("feedback") if isinstance(verdict, dict) else None
            if passed:
                accepted = draft_ref
                break

            # Discard rejected draft immediately to free worker storage.
            cozy.release(draft_ref)
            remote_artifacts.remove(draft_ref)
            if isinstance(feedback, str) and feedback.strip():
                prompt = f"{rewritten.prompt} Fix: {feedback.strip()}"

        if accepted is None:
            raise RuntimeError(f"Hero shot did not pass quality gate after {max_attempts} attempts.")

        refine_inputs: cozy.models.FaceIdentityRefineFacesRequest = {"image": accepted}
        if reference_face is not None:
            refine_inputs["references"] = [reference_face]
        refined = cozy.run(
            cozy.models.FACE_IDENTITY_REFINE_FACES,
            refine_inputs,
            stays=True,
            project=project,
        )
        refined_ref = refined.artifact
        remote_artifacts.append(refined_ref)

        upscale_request: cozy.models.UpscaleModelsUpscaleImageRequest = {
            "image": refined_ref,
            "resolution": "2160p",
        }
        final = cozy.run(
            cozy.models.UPSCALE_MODELS_UPSCALE_IMAGE,
            upscale_request,
            project=project,
        )
        final.download(dest=output_path)
        return output_path
    finally:
        for artifact in remote_artifacts:
            cozy.release(artifact)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a judged & refined hero shot via Cozy.")
    parser.add_argument("concept", help="Short creative brief for the hero shot.")
    parser.add_argument("--face", type=Path, default=None, help="Optional reference face image.")
    parser.add_argument("--out", type=Path, default=Path("hero_shot.png"), help="Output image path.")
    parser.add_argument("--attempts", type=int, default=3, help="Max VLM-judged attempts.")
    parser.add_argument("--project", type=str, default=None, help="Optional Cozy project id/name.")
    args = parser.parse_args()

    saved = generate_hero_shot(
        args.concept,
        reference_face=args.face,
        output_path=args.out,
        max_attempts=args.attempts,
        project=args.project,
    )
    print(f"Saved hero shot to {saved}")


if __name__ == "__main__":
    main()

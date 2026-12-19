"""Hero-shot workflow example using the pure-Python Cozy SDK (`cr-405`).

Demonstrates:
1. Prefetching downstream models (`PUT /v1/upcoming`)
2. Memoizing prompt rewriting (`memo` + `POST /v1/projects/{id}/rewrite`)
3. Parallel candidate fan-out with `join_all` + typed `client.models.flux_3_klein.image(...)`
4. Structured-JSON VLM judging (`ask_json`)
5. Automatic RAII cleanup via `ScopedArtifact` (`with`) — host owns final cleanup
6. Optional face refinement (`face-identity/refine_faces`) + 4K upscale (`upscale-models/upscale_image`)
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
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
    candidates: int = 3,
    project: str | None = None,
    client: cozy.CozyClient | None = None,
) -> Path:
    """Run the full rewrite -> parallel generate -> judge -> refine -> upscale pipeline."""
    ctx = client if client is not None else cozy.CozyClient(project=project)
    candidate_count = max(1, min(8, candidates))

    ctx.prefetch(
        [
            cozy.models.FLUX_3_KLEIN_IMAGE,
            cozy.models.QWEN4_ASK,
            cozy.models.FACE_IDENTITY_REFINE_FACES,
            cozy.models.UPSCALE_MODELS_UPSCALE_IMAGE,
        ]
    )

    prompt = ctx.memo(
        f"hero-shot:rewrite:{abs(hash(concept))}",
        lambda: ctx.rewrite(
            concept,
            tool=cozy.models.FLUX_3_KLEIN_IMAGE,
            mode="expand",
            aspect_ratio="16:9",
            project=project,
        ).prompt,
    )

    def make_candidate_task(seed: int) -> Callable[[], cozy.RunResult]:
        req: cozy.models.Flux3KleinImageRequest = {
            "instructions": prompt,
            "aspect_ratio": "16:9",
            "megapixels": 2,
            "seed": seed,
        }
        return lambda: ctx.models.flux_3_klein.image(req, project=project)

    draft_runs = ctx.join_all([make_candidate_task(1001 + idx) for idx in range(candidate_count)])

    best_score = -1.0
    winning_ref: cozy.ArtifactRef | None = None
    for run in draft_runs:
        with run.artifact as draft:
            verdict = ctx.ask_json(
                (
                    f"Grade this hero shot against brief {concept!r}. "
                    "Check framing, lighting, and anatomical fidelity."
                ),
                images=[draft],
                schema=JUDGE_SCHEMA,
                project=project,
            )
            raw_score = verdict.get("score") if isinstance(verdict, dict) else None
            score = float(raw_score) if isinstance(raw_score, (int, float)) else 0.0
            if winning_ref is None or score > best_score:
                best_score = score
                winning_ref = draft.take_handle()

    if winning_ref is None:
        raise RuntimeError("Hero shot workflow produced no candidate drafts.")

    pre_upscale: cozy.ArtifactRef = winning_ref
    if reference_face is not None:
        refine_req: cozy.models.FaceIdentityRefineFacesRequest = {
            "image": winning_ref,
            "references": [reference_face],
        }
        with ctx.models.face_identity.refine_faces(refine_req, project=project).artifact as refined:
            pre_upscale = refined.take_handle()

    upscale_req: cozy.models.UpscaleModelsUpscaleImageRequest = {
        "image": pre_upscale,
        "resolution": "2160p",
    }
    with ctx.models.upscale_models.upscale_image(upscale_req, project=project) as final:
        final.download(dest=output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a judged & refined hero shot via Cozy.")
    parser.add_argument("concept", help="Short creative brief for the hero shot.")
    parser.add_argument("--face", type=Path, default=None, help="Optional reference face image.")
    parser.add_argument("--out", type=Path, default=Path("hero_shot.png"), help="Output image path.")
    parser.add_argument("--candidates", type=int, default=3, help="Parallel candidate drafts.")
    parser.add_argument("--project", type=str, default=None, help="Optional Cozy project id/name.")
    args = parser.parse_args()

    saved = generate_hero_shot(
        args.concept,
        reference_face=args.face,
        output_path=args.out,
        candidates=args.candidates,
        project=args.project,
    )
    print(f"Saved hero shot to {saved}")


if __name__ == "__main__":
    main()

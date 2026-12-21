# Explicit identity controls

Add `identity_subjects` to a human case in a standalone manifest or benchmark suite. Use one entry per reference image in its original binding order. Use a nonempty name for each required person and `null` for a pose, style or background donor.

```json
{
  "id": "duet",
  "category": "multi_ref",
  "title": "Singer and guitarist",
  "prompt": "Place the singer and guitarist on the stage.",
  "ref_paths": ["singer-front.png", "singer-profile.png", "guitarist.png", "stage.png"],
  "is_human": true,
  "identity_subjects": ["singer", "singer", "guitarist", null]
}
```

For `score`, put the same four images in `reference` and `extra_references`. Changing only the labels changes scoring and comparison identity. The render still uses the same original references. Existing unlabeled datasets retain their legacy per-view behavior, which can reuse an output face for unrelated views. Use explicit labels to qualify distinct people.

Each named reference must contain exactly one detectable face. Multiple views contribute unit-normalized embeddings to one normalized center per person. Each frame uses one Hungarian assignment with the existing matcher similarity floor and no position bonus. Each output face can match only one person. A missing match contributes zero to a partially observed group. No matches leave the similarity absent. Detection and embedding failures are incomplete evidence. The threshold has not been calibrated for the supplied dataset or identities.

A named subject requires a configured FaceID scorer. All-null labels omit the FaceID measurement. A missing required identity blocks the standalone quality gate even among otherwise successful examples. The benchmark marks that render invalid for kernel qualification. The standalone CLI writes the verdict into its report. Read the verdict explicitly when automating this check.

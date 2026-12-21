# Measuring registered edits

Use `cozy-eval score` with an optional `edit_mask` on an `edit` item. Put the mask in the benchmark dataset beside the primary reference. The mask is evaluation evidence. It is never an additional reference sent to the generator or judge.

| Field | Meaning |
|---|---|
| `path` | Dataset-relative path to a binary, opaque black and white PNG. White allows edits. Black protects the source. |
| `sha256` | Required SHA-256 of the mask file, optionally prefixed with `sha256:`. |
| `delta_e_threshold` | Integer CIE76 threshold. A pixel counts as changed only when its color distance exceeds this value. |
| `min_changed_inside` | Required changed pixel count in white. Must be positive and attainable. |
| `max_changed_outside` | Maximum changed pixel count in black. Zero requires all protected pixels to stay within tolerance. |

The source, output and mask must have equal dimensions. Use this check when the edit is meant to preserve geometry. Exclude requested camera changes and arbitrary reframing. Choose tolerances with representative no-edit reconstruction controls and inspect errors on held-out edits. Only RGB is evaluated. Preserve separate alpha checks where necessary.

The scorecard reports changed pixel counts, and `scores.json` stores counts and limits under each item's `extra_metrics`. A missing rendered result, insufficient change inside or excess change outside fails the absolute gate even if the VLM approves. The comparison stamp binds the primary RGB content, geometry, mask digest and thresholds. Different requirements should be rescored. Check the report's gate verdict when automating qualification. Existing suites with no mask keep their previous behavior.

A successful spatial constraint only proves where changes occurred and how many pixels changed. Verify the requested object, color or text separately. A broad scene edit is outside the scope of this measurement.

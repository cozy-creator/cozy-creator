# Reference scoring for release benchmarks

`cozy-eval bench rc` and `cozy-eval bench report` share native scoring flags. The process running `cozy-eval` loads the weights. The `--machine` flag selects a render or VLM worker. For GPU scoring, invoke a CUDA-enabled executable on the intended scoring host. Supply existing local weights. No scorer downloads its own model.

```sh
cozy-eval bench rc --machine "$RENDER_WORKER" --version "$VERSION" \
  --dataset "$DATASET" --cache-dir "$CACHE" --out "$REPORT" \
  --yunet-model "$DETECTOR" --arcface-model "$EMBEDDER" --no-vlm
```

Without `--no-vlm`, RC scoring retains the VLM judge. `--no-vlm` disables judging only. Any explicitly selected prompt rewriting arms still run. To score existing media without rendering or a VLM, use the same suite and weights.

```sh
cozy-eval bench report --dataset "$DATASET" --cache-dir "$CACHE" --out "$REPORT" \
  --yunet-model "$DETECTOR" --arcface-model "$EMBEDDER"
```

- For automatic discovery, use `--face-id-dir DIR` containing `yunet*.safetensors` and either `arcface*.safetensors` or `auraface*.safetensors`. Discovery uses deterministic filename order.
- FaceID uses human cases (`is_human: true`) with input reference images. A clip’s similarity to its own first frame does not establish a match to a reference. Existing multi-reference scoring averages the views containing detectable faces. Use curated identity references until the dataset can explicitly distinguish pose and style donors.
- Optionally add `--clip-vision-model FILE` and `--dinov2-weights FILE` for whole-image comparisons to references. Keep these diagnostic scores separate from facial identity.
- `report-data.json` records the scoring device, ordered input digests (YuNet, ArcFace, CLIP vision, sibling CLIP config, DINOv2, omitting absent files) and counts per metric under `scoring`. A measurement requires a finite similarity on a distinct scored record. Inspect the per-record failure flags and integrity warnings before interpreting counts. Neither a missing score nor an empty set is a successful match.
- `bench rc --dry-run` and `bench report --skip-eval` skip scorer loading and report no measurements. Live RC validates weight paths before rendering. The loaders read and validate the actual model contents at scoring time to avoid holding evaluator weights during rendering.

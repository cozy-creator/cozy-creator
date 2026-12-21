# Numerical sensitivity on matched captures

`cozy-eval sensitivity` measures complete tensors exported by an experiment. It reads local files and produces Markdown and JSON. It cannot launch a model, reproduce a kernel from its name, or infer a missing output. Capture the real high-precision and quantized paths on a worker first. This tool cannot verify how an external producer generated those files.

## Run an analytic control

Here the high-precision operator is the identity and the input row is `[10, 1]`. Perturbing the first diagonal weight by +1 gives `[20, 1]`. Restoring that weight recovers the reference. Run in a new empty directory using Bash.

```bash
printf '\x00\x00\x20\x41\x00\x00\x80\x3f' > x.f32
printf '\x00\x00\xa0\x41\x00\x00\x80\x3f' > quantized.f32
cat > inputs.json <<'JSON'
{
  "schema": "cozy.sensitivity/1",
  "model": "identity@1",
  "recipe": "diagonal-control@1",
  "captures": [
    {
      "layer": "block.0",
      "case_id": "example",
      "probe": "operator",
      "split": "calibration",
      "task": "control",
      "conditioning": "none",
      "step": 0,
      "seed": 42,
      "input_shape": [1, 2],
      "output_shape": [1, 2],
      "reference": {"input": "x.f32", "output": "x.f32"},
      "candidate": {"input": "x.f32", "output": "quantized.f32"},
      "restored": {"input": "x.f32", "output": "x.f32"}
    }
  ]
}
JSON
cozy-eval sensitivity --manifest inputs.json --out-md sensitivity.md --out-json sensitivity.json
```

Expect relative L2 of `10 / sqrt(101)`, about 0.995, and reduction 1.0. A perturbation of the same magnitude in the other channel would give about 0.0995.

## Collect meaningful pairs

- Record the source revision or checkpoint digest in `model` and the actual precision, recipe revision and pinned operator/build in `recipe`. Use one manifest per comparison. Choose one probe for each capture.
- `operator` compares actual outputs on identical input activations. Include relevant conditioning and any activation quantization in the test. `denoiser` compares final denoiser outputs at the same step and latent. `logits` compares teacher-forced token distributions with one complete vocabulary per row. Do not compare free-running sequences with different token histories.
- Use `restored` only for an observed rerun with the named layer restored and all other low-bit settings unchanged. Omit that field if no such rerun exists. With a common candidate, larger positive reduction means more error recovered. A negative value means the restoration increased error. Correlated layer errors require validating the final combination as a separate recipe.
- Tensors are finite, little-endian, row-major F32 files with extension `.f32` under the manifest directory. Include the full shape. The last axis is the channel or vocabulary width, capped at 1,048,576. The remaining dimensions form the row index. If the operation has several inputs, export a deterministic, identically ordered flat bundle covering them all. The input for the candidate, reference and optional restoration must match byte for byte.
- Record `case_id`, `task`, `conditioning`, `step`, `seed` and `layer`, for example a separate row for every edited task, timestep and seed. Use `calibration` to select interventions. Evaluate the shortlist on separate `held-out` examples. Reused case identifiers or input bytes across splits and duplicate entries in a group are errors. Separate related prompts, source assets and subjects when constructing splits. A digest check alone cannot establish independence.
- Metadata, compressed taps, 256-value sketches and weight errors alone cannot establish these measurements. A capture exporter must provide the actual full tensors declared by the shape. Output paths must be distinct from all source files.

## Interpret the result

The report records input peak magnitude, zero-based peak row and channel, input RMS and tensor digests. Each comparison streams rows into f64 accumulators. Normalized L2 is the full error norm divided by the reference norm. A zero reference gives 0 for exact equality and null otherwise. Inspect absolute RMS and maximum absolute error for zero or near-zero references. Row p99 uses nearest rank over every row up to 4096, then 4096 deterministic midpoint samples across the row axis. Absolute maximum, worst row RMS and L2 always use every element.

Groups preserve split, probe, case, task, conditioning, seed, step and shapes. Within a group results are sorted by decreasing relative L2 or by mean KL(reference || candidate) in nats for logits. Top-1 disagreement breaks ties in logits by the lowest token index. Restoration benefit breaks ties in ranking. Reduction is one minus restored error divided by candidate error, using absolute RMS for tensors and mean KL for logits. Reduction is undefined when candidate error is zero. A successful command certifies measurement completion only. Final quality and hardware performance require independent qualification.

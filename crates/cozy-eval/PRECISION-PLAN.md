# Choosing candidates under a tensor payload budget

Use `cozy-eval precision-plan` with the JSON from `tfs measure`. Supply one report per candidate scheme and a budget in bytes. Only include schemes supported by the intended execution path. The command writes a numerical screening result to stdout and makes no changes to a checkpoint.

```sh
tfs --json measure REF --scheme nvfp4 --component transformer > low.json
tfs --json measure REF --scheme int8.convrot --component transformer > medium.json
cozy-eval precision-plan --report low.json --report medium.json \
  --max-payload-bytes 16000000000 > candidates.json
```

Use `--keep component:key` as many times as needed to retain a sensitive tensor at its source dtype. A missing protected key, an infeasible budget or incompatible measurement evidence fails the command. Capture real sensitivity separately when deciding which keys to protect.

## What the numbers mean

The budget covers the union of measured tensor keys. Each tensor may use its original source layout or any measured alternative for that key. No cost for unmeasured tensors, metadata, runtime workspaces, alignment between tensors or deduplication is included. The source cost comes from shape and dtype. Multi-pass encoders can read the same data more than once.

For a given error limit, pick the smallest eligible payload for each independent tensor. If this exceeds the budget, the limit is infeasible. Search the sorted measured relative Frobenius errors to find the smallest feasible maximum error. Equal payloads prefer the lower error and then deterministic scheme order. A report ID identifies the corresponding encoding parameters in the measurement file.

The result is always marked `production_qualified=false`. The command checks evidence consistency but cannot authenticate arbitrary input files. Preserve the original reports. A row with low reconstruction error can still damage generation. Validate the complete mixed recipe against held-out activations, supported kernels, rendered quality, actual peak VRAM and wall time before considering any default.

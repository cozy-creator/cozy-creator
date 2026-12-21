# Plan and measure a quantization

```sh
tfs plan base.cozytensors --scheme nvfp4 --component transformer --json
tfs measure base.cozytensors --scheme nvfp4 --component transformer --max-buffer-mib 64 --json
```

Use the same scheme, component, include and exclude arguments as `tfs quantize`. The default is `int8.convrot`. An explicit include can override default GGML exclusions. Matching an ineligible key with an explicit include is an error. Both verbs reject destinations and resume keys. They use the CPU path and never create a checkpoint writer.

- **Plan** resolves the source and checks the selector, encoding layout and buffer bounds. For a portable file it reads only the header. It cannot establish payload integrity. The planned bytes sum the selected encoded parts before deduplication. Unchanged tensors and container overhead are outside that total.
- **Measure** opens the input through the regular TensorFS reader, processes bounded row chunks and discards encoded parts. Input resolution may populate the source cache. Opening a complete portable checkpoint can verify and admit all input chunks. The reported read count measures producer reads, including NVFP4's separate maximum scan. The buffer cap applies to conversion buffers. Source caches, metadata and JSON are separate.

The JSON document includes the selection, the first exclusion reason per skipped key, and per-key measurements when requested. Relative Frobenius error measures the square root of summed squared reconstruction error divided by source energy. Zero-energy tensors report zero on exact reconstruction. Unsupported clipping counters are null. The largest row outlier locates the largest peak-to-RMS ratio within any nonzero row, with zero-based row and column indices. This statistic describes weight distribution. Sensitivity ranking requires activation or output measurements.

These commands cover the ten direct conversion schemes. Package recipes remain separate, and TensorFS has no SVDQ fitter. Changes to the shared conversion source advance the producer fingerprint. Complete outstanding writer journals with the binary that created them.

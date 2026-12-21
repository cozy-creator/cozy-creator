# Inspect a TensorFS conversion

Use an unused local file for the evidence. The ordinary summary and checkpoint stay identical with and without the report.

```sh
tfs quantize base.cozytensors --scheme ggml.q8_0 --dest candidate.cozytensors --report evidence.json --json
jq '.coverage' evidence.json
jq '[.tensors[] | select(.status == "measured")] | sort_by(-.measurement.relative_frobenius) | .[:10]' evidence.json
```

The report records numerical measurements. A successful command also confirms checkpoint publication. A complete report can survive a later commit failure. The command refuses an occupied report path and flushes the report before calling commit. Streaming uploads can already have sent data chunks at this point.

The schema is `tensorfs.quantization-report/1`. The source header, optional calibration header and converter implementation identify the inputs. The identity field is the quantizer's resume identity. Each component and key pair appears once, including skipped tensors.

| Status | Meaning |
|---|---|
| measured | The producer reconstructed this tensor during this call. |
| reused | An interrupted writer already journaled the result. No fresh measurements exist. |
| unmeasured | A component-filtered library call deferred a selected key. |
| excluded | The tensor was outside the selection. |

Coverage counts tensors. A missing measurement or unsupported saturation counter is JSON null. The legacy summary still counts available saturations only. Only the report's saturation coverage indicates whether all measured keys have counters. An incomplete selection has no overall worst error. Zero-energy inputs that reconstruct exactly retain the producer's zero relative error.

Logical bytes describe the source dtype and shape. Source payload bytes include encoded companion parts. Source bytes read count repeated passes, including NVFP4's maximum scan. New bytes written count the encoded payload before deduplication. These quantities do not predict filesystem growth or peak VRAM.

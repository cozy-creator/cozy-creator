# Designing native inference for Cozy Creator

**Design review · 18 December 2026**  
Owner for this review is Paul Fidika's inference architecture audit. Branch `codex/inference-design-20261218` starts at master `722a51185f833724fecc1eda2f309d38c38ec819`. The reviewed implementation is [rc/0.29.0 at 5d5257e21d](https://github.com/cozy-creator/cozy-creator/tree/5d5257e21de467b649a029dffe9e72dfb62d23f1). The documentation base, the active development line and the release pull request have different contents.

## What a model author should be able to assume

A Rust model should describe the mathematics, the interpretation of its inputs and the points where work can safely pause. Changing device count, memory pressure or a kernel implementation should preserve those semantics. The engine must be able to explain the decision it made and reproduce a failure without relying on the machine's current queue.

The review follows FLUX.3 Klein, MiniMax H3 and LTX through the native execution path. It covers Strassen, its C++ device kernels, TensorFS, Varena, CUDA graph replay, admission, interruption and multi-GPU execution. The main question is which changes would have prevented the recent regressions.

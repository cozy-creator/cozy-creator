# CPU results and reproduction

[Overview](README.md) · [Source findings](AUDIT.md) · [Design](DESIGN.md)

**Local Linux x86-64, 18 December 2026.** Creator `5d5257e21de467b649a029dffe9e72dfb62d23f1` from `git archive`. Rust 1.99.1, Cargo 1.99.1, locked offline dependencies, fresh target, no incremental compilation, unoptimized tests without debug information. No GPU execution, CUDA compilation, worker deployment, or real-media testing.

## Unmodified Strassen

Built `cargo test --locked --offline -j4 -p strassen --lib --no-run`, then invoked the produced executable from `crates/strassen`. The full library suite with two test threads passed **229 of 232**. The same three failures are analyzed in the [audit](AUDIT.md).

| Failure | Observed |
| --- | --- |
| `v1::yield_gate::tests::bind_gang_yields_all_ranks_and_restores_world_size` | Unexpected `Err(Cancelled)` on rank join |
| `v1::nn::attention::gqa_tests::missing_attn_sidecar_symbol_warns_on_auto_and_errors_on_explicit_pin` | Message names `attention_forward`. The assertion requires `strassen_attn_fwd`. |
| `v1::nn::tests::strassen_v1_boundary_lock_enforced_across_all_model_crates` | Prose mentioning `varena` in a Hunyuan pipeline comment triggered the token filter. |

Ran the first test separately using `--exact` and `--test-threads=1` in 100 fresh processes. It still starts two worker threads internally. Failures were 45 on line 982 plus 39 on line 983. Sixteen runs passed. All 84 failures reported `Cancelled`. See [per-run observations](resume.csv). Repetition demonstrates a timing-sensitive implementation. A different scheduler or CPU may give another count.

## Targeted tests in an isolated export

The following files add local `#[test]` functions beside existing private functions. The assertions reproduce the observed behavior at this revision. A passing test here often means the problematic behavior was present. No inference code was changed.

| Probe | Result | Evidence limit |
| --- | --- | --- |
| [Queue](probes/queue.rs) | Three prior overtakes. With two slots and jobs 1, 5, 6 the actual order was `[5, 6, 1]`. | Queue order only. Starting both requires both to be eligible. |
| [Klein](probes/klein.rs) | The real estimator returned 897,581,056 and 935,329,792 bytes. A manually derived four-buffer bound using the real configuration was 976,748,544 bytes. | Source lifetimes and arithmetic. No device allocation trace. |
| [Graph slots](probes/graph.rs) | A third distinct key hit `max_graph_slots (2)` after the first two owners were dropped. | Real CPU slot table. No driver or GPU byte count. |
| [Weights](probes/weights.rs) | Reversing two linear dimensions passed the element-count helper. | That helper alone. No end-to-end invalid checkpoint was loaded. |
| [Runtime](probes/server.rs) | Both ranks received a 512 MiB floor for a 12 GiB scheduled peak and 20 GiB stored. H3 Image probe returned degrees 1, 2, 4, 7 and 8. | Helper inputs and deterministic capability registry. No live collective or device allocation. |

Four existing CPU checks passed for app geometry (waves 2a and 2b), gang floors and parallel capabilities. The separate Engine queue filter passed 11 existing tests, and Klein passed all 9 existing library tests, excluding the audit probes. These successful tests do not cover the counterexamples above. The proposed [standalone planner example](memory_example.rs) passed five additional tests separately.

## Reproduce locally

From the documentation worktree with the pinned commit available and dependencies cached, run the [script](reproduce.sh) with a new absolute scratch directory. It uses Git, Bash, Cargo, jq and tar. Set `OFFLINE=0` if the Cargo cache needs populating.

```sh
bash docs/inference/reproduce.sh "$HOME/cozy_v2/.local/creator-review-$(date +%s)"
```

The script exports the pinned tree, runs the unmodified target first, then adds just the probe functions to that export. It preserves logs and exits nonzero if the baseline fails. The scratch directory contains disposable compiler output and the export. Keep required logs before clearing your own generated files. It never operates on live projects or a GPU.

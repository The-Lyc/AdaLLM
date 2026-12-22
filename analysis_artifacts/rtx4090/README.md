# AdaLLM experiments on the RTX 4090

This archive contains **98 completed inference runs** with 306,368 layer records,
**4,230 measured copy-engine trials**, two TightLLM profiles and four stable KVPR
measurements. The data come from the RTX 4090 experiments. The A800 runs are
outside this release.

[Project home](../../README.md) · [Run index](results/runs.csv) · [Raw data](raw) · [Checksums](SHA256SUMS)

## Recompute the tables

Run this from the repository root with Python 3.10 or newer. Only the Python
standard library is needed. The script reads the ZIP files directly.

```bash
python3 analysis_artifacts/rtx4090/reproduce.py
```

It checks all 105 raw files against [SHA256SUMS](SHA256SUMS), computes the
tables below and compares them with the checked-in CSVs. To write another
copy, run with `--output-dir /tmp/adallm-results`.

## Map from the paper to the measurements

| Paper | Inputs | Recomputed table and coverage |
| --- | --- | --- |
| Fig. 4 · contention | [OPT-2.7B](raw/throughput/opt-2.7b) and [OPT-6.7B](raw/throughput/opt-6.7b) | [Signed imbalance](results/contention.csv) for all observations with one or two active workers in the 1K TightLLM traces. The exact plotting windows are unavailable. |
| Fig. 11 · adjacent slopes | [OPT-2.7B](raw/ablation), [OPT-6.7B and Llama 2 7B](raw/planning) | [48 runs](results/planning.csv) in 24 matched pairs. Select `no_async_plan` for the 24 synchronous bars. |
| Fig. 13 · copy engine | [Main sweep](raw/ce/matrix) and [32 KiB supplement](raw/ce/supplement-32k) | [CPU and device medians](results/ce.csv) for 1,024 independent H2D copies per trial. |
| Fig. 14 · imbalance | [Stable](raw/throughput/opt-2.7b/stable) and [I/O](raw/throughput/opt-2.7b/io) | [16 mean absolute imbalances](results/imbalance.csv) across four prompt lengths, two systems and two environments. |
| Figs. 16–18 · decode throughput | [Stable](raw/throughput/opt-2.7b/stable), [I/O](raw/throughput/opt-2.7b/io) and [compute](raw/throughput/opt-2.7b/sm) | [24 OPT-2.7B points](results/throughput.csv) for AdaLLM and TightLLM. The [four stable KVPR rows](raw/baselines/kvpr-opt-2.7b-stable.tsv) include the original latencies and throughput. |
| Fig. 19 · ablations | [Stable](raw/ablation/stable) and [I/O](raw/ablation/io) | [40 runs](results/ablation.csv) covering five variants at four prompt lengths. Only the stable runs have measured kernel timelines. |
| Project overview · feedback | [I/O](raw/throughput/opt-2.7b/io/1k) and [compute](raw/throughput/opt-2.7b/sm/1k) | [Signed means per engine step](results/feedback.csv) for all 143 steps in each 1K run, including prefill and the draining batch. |

The 16 OPT-2.7B `full` and `no_async_plan` runs are shared between Figures 11
and 19. The run index lists each capture once. The `1k` through `8k` labels
refer to workload settings. The manifest records prompt repetitions and the
traces record the actual scheduled tokens.

These files cover a subset of the paper. They do not include the original MFU
and linearity sweeps for Figures 5 and 7, the Table I measurements, or the full
set of Llama and baseline curves. The cross-platform averages require the full
benchmark matrix. No missing measurements have been filled in from plotted values.

## Inspect one run

```bash
run=analysis_artifacts/rtx4090/raw/throughput/opt-2.7b/io/1k/adallm.zip
unzip -p "$run" manifest.json
unzip -p "$run" layers.jsonl | head -n 2
```

Each ZIP holds the following records when available.

| Member | Meaning |
| --- | --- |
| `manifest.json` | Run tag, model, generation settings, CPU/GPU memory settings, planner, transfer backend and applicable pressure controls. |
| `layers.jsonl` | Flat profiler output, one row per step and layer. Includes CUDA event times, replay counts and controller feedback. A null imbalance means no observation. |
| `prehook.jsonl` | Per-step pre-hook counters and CPU timings. |
| `step_metrics.jsonl` | Host step boundaries in monotonic seconds and request counters. |
| `resource_steps.jsonl` and `pressure.csv` | Per-step contention settings, active workers and pressure samples. Requested targets can differ from delivered capacity. |
| `nvtx.csv` | Original start/end timestamps in ns for the inference loop, step ranges and layer compute ranges. |
| `kernels.csv` | Runtime launch time and GPU kernel start/end times in ns, joined by correlation ID for compute stream 7. |

The flat layer records preserve the measured values. Model paths are reduced
to checkpoint names. Manifests omit machine paths, and staged resource flags
are stored as named fields. The Nsight exports retain the timing rows used by
the analysis and omit unrelated process and machine metadata. ZIP timestamps
are fixed for reproducibility. Use the run tag to identify a capture.

The [2K I/O gather run](raw/ablation/io/2k/no_segment_dma.zip) includes an
interrupted 41-step attempt in `incomplete_layers.jsonl` and
`incomplete_prehook.jsonl`. The completed trace starts again at step zero and
contains 95 model steps. Only the completed records enter the tables.

## Reading the results

- **Decode throughput.** A pure decode step schedules one token per active
  request in these traces. Sum scheduled tokens and NVTX durations over the
  same steps, including the shrinking-batch tail. The contention runs use
  staged background processes. See the [timing analyzer](../../tools/analyze_per_layer_timing.py).
- **Imbalance.** The feedback signal is I/O readiness minus compute readiness
  at the attention boundary, in milliseconds. Positive values mean waiting for
  data. Figure 14 uses the mean absolute value over non-null observations after
  skipping step zero. Use the recorded `imbalance_ms` field directly.
- **Planning.** Within a decode step, compare adjacent non-null gain snapshots
  with a successor layer left to plan. The symmetric change is
  `2 × abs(g2 − g1) / (abs(g1) + abs(g2))`. The table reports the fraction
  at or below 10%, including carried-forward estimates. See the
  [original analysis](../../tools/summarize_spec_claim_metrics.py).
- **Copy engine.** The [original CSVs](raw/ce) include all measured sweep
  configurations, with 15 trials per configuration. Compare `persegment_pipe`
  with `batch_pipe` for CPU publication, then `batch_nonpipe` with
  `batch_pipe` for the device interval. CPU and device times can overlap.
- **Ablations.** The numerator is prompts × fixed output length. The denominator
  is the full NVTX inference loop for stable runs and the elapsed span of the
  step records for I/O runs. Measured bubble time is the GPU span minus summed
  active kernel time per layer. Blank cells indicate missing kernel timelines.
  The paper labels contention-side bubble values as model estimates.
  See the [ablation analyzer](../../tools/analyze_component_ablation.py).

## Transfer modes and experiment labels

The archived `full` variant uses `segment` with the state machine and
asynchronous planning enabled. It copies contiguous KV segments separately.
The optional `ce_pipeline` backend batches commands and enables pipelined
execution of independent copies. Figure 13 isolates these optimizations in a
microbenchmark. Figure 19 measures the `segment` configuration.

| Variant | Change from `full` |
| --- | --- |
| `no_async_plan` | Build non-reused plans synchronously. The stable reuse path remains active. |
| `no_state_machine` | Use the base feedback controller. |
| `no_segment_dma` | Pack selected blocks on the CPU before DMA. |
| `no_segment_dma_uva` | Copy through a GPU kernel using unified virtual addressing. |

The [TightLLM profiles](raw/baselines) are inputs for the reproduced baseline.
AdaLLM's feedback planner runs without a profile. The [experiment history](../../docs/runkv_test_history.md)
and [benchmark configurations](../../configs) provide further context.

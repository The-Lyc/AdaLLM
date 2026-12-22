# AdaLLM

**Profiling-Free Adaptive KV-Offloading System for Memory-Constrained LLM Inference**

[简体中文](README.zh-CN.md) · [Quick start](docs/adallm_quickstart.md) · [RTX 4090 data](analysis_artifacts/rtx4090/README.md) · [Run index](analysis_artifacts/rtx4090/results/runs.csv)

AdaLLM is a research fork of [vLLM](https://github.com/vllm-project/vllm) that
adapts KV-cache offloading **at each decoder layer**. When CPU-to-GPU transfers
fall behind, AdaLLM reconstructs more historical keys and values on the GPU.
When GPU compute becomes scarce, it fetches more KV blocks instead. The
controller learns from the timing of the running workload without an offline
hardware profile.

## Contributions

| Mechanism | How it works |
| --- | --- |
| [Layer-wise feedback](vllm/v1/worker/opt_dynamic_replay.py) | Measure the gap between I/O readiness and compute readiness at the attention boundary. Adjust a block budget and assign contiguous suffixes of requests to replay. |
| [Stability control](vllm/v1/worker/imbalance_controller.py) | Separate steady operation, transition detection and tracking so that a transient timing spike has less influence on the budget. |
| [Speculative planning](vllm/v1/worker/gpu_model_runner.py) | Build a future replay plan on a CPU thread while the GPU executes. Reuse prior work when the allocation is stable and finish attention metadata on the main thread. |
| [Segmented DMA](csrc/runkv_ce/encoder.h) | Skip replayed blocks and copy the remaining contiguous KV ranges directly. An optional copy-engine backend batches publication and pipelines independent copies. |

## How the controller responds

![RTX 4090 layer timing for OPT-2.7B. After I/O or compute workers start at steps 16 and 32, AdaLLM stays closer to zero imbalance than TightLLM.](docs/assets/adallm/feedback.svg)

Each point averages 31 layer boundaries. Positive values mean the GPU is
waiting for data. Negative values mean compute finishes later. The chart
compares AdaLLM with our [TightLLM implementation](vllm/v1/worker/tightllm_ilp_planner.py)
over the first 48 engine steps. A worker starts at step 16 and another at step 32.

[All 143 steps per run](analysis_artifacts/rtx4090/results/feedback.csv) ·
[Raw I/O traces](analysis_artifacts/rtx4090/raw/throughput/opt-2.7b/io/1k) ·
[Raw compute traces](analysis_artifacts/rtx4090/raw/throughput/opt-2.7b/sm/1k)

## Paper results

The paper reports the following **mean decode throughput gains**. Each
setting compares AdaLLM with the fastest of TightLLM, KVPR and FlexGen.
Each column averages 16 settings across the RTX 4090 and A800, four models
and four prompt lengths from 1K to 8K.

| Stable resources | I/O contention | Compute contention |
| :---: | :---: | :---: |
| **+4.3%** | **+26.9%** | **+85.2%** |

The [RTX 4090 release](analysis_artifacts/rtx4090/README.md) contains **98 inference runs**
and **4,230 copy-engine trials**. The [full-system ablations](analysis_artifacts/rtx4090/results/ablation.csv)
used per-segment copies (`segment`). The [copy-engine microbenchmark](analysis_artifacts/rtx4090/results/ce.csv)
isolates batch publication and pipelined execution.

## Recompute the RTX 4090 tables

With Git and Python 3.10+ you can verify the data and regenerate the tables
on a CPU. No model weights, CUDA installation or Python packages are required.

```bash
git clone https://github.com/The-Lyc/AdaLLM.git
cd AdaLLM
python3 analysis_artifacts/rtx4090/reproduce.py
```

[Decode throughput](analysis_artifacts/rtx4090/results/throughput.csv) ·
[Mean absolute imbalance](analysis_artifacts/rtx4090/results/imbalance.csv) ·
[Planning stability](analysis_artifacts/rtx4090/results/planning.csv) ·
[Checksums](analysis_artifacts/rtx4090/SHA256SUMS)

## Run inference

Follow the [build and inference guide](docs/adallm_quickstart.md) for
[OPT-2.7B](docs/adallm_quickstart.md#opt-27b) or
[Llama 2 7B](docs/adallm_quickstart.md#llama-2-7b). Both examples use one
GPU and enable the feedback controller, state machine and asynchronous
planning. With the observation scripts, set `DRY_RUN=0` to apply decisions.

The source keeps the **RunKV** name for runtime options, scripts and trace
fields. Start with the [benchmark presets](configs), [Llama 2 guide](docs/runkv_llama2.md)
or [experiment history](docs/runkv_test_history.md). See the [implementation notes](docs/adallm_quickstart.md#implementation-notes)
for the precise control and planning rules. The fork retains vLLM's
[Apache 2.0 license](LICENSE).

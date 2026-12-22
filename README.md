# AdaLLM

**Profiling-Free Adaptive KV-Offloading System for Memory-Constrained LLM Inference**

[简体中文](README.zh-CN.md) · [Quick start](docs/adallm_quickstart.md) · [Reproduction steps](#reproduce-figure-14b) · [RTX 4090 data](analysis_artifacts/rtx4090/README.md)

When a language model generates a token, each attention layer needs the keys
and values (KV) of earlier tokens. Long prompts and large batches can make
this cache too large for GPU memory. Keeping it in CPU memory frees space,
but the GPU can then spend much of its time waiting for data.

**AdaLLM decides at each layer how much KV to fetch and how much to rebuild.**
This [vLLM](https://github.com/vllm-project/vllm) fork measures the running
workload directly. It can adjust when other jobs start competing for PCIe
bandwidth or GPU compute, without an offline hardware profile.

## Why extra computation can save time

<p align="center">
  <img src="docs/assets/adallm/fig03-recomputation.png" width="620" alt="Figure 3. Transferring the full KV cache leaves gaps between GPU operations. Recomputing part of the cache shortens the transfer and fills the gaps.">
</p>

**Figure 3.** In the top timeline, the GPU finishes its work in blue before
the green transfer ends. In the bottom timeline, it uses that idle time to
recompute some KV entries, shown in yellow. This extra work is called
**replay**. Fewer bytes cross PCIe, so the next layer can start earlier.
If GPU compute becomes scarce, AdaLLM reduces replay and fetches more KV.

## How AdaLLM adapts during decoding

<p align="center">
  <img src="docs/assets/adallm/fig06-overview.png" width="800" alt="Figure 6. The GPU compute path and copy engine report their ready times to a controller that selects a replay budget and builds the next execution plan.">
</p>

**Figure 6.** The data plane on the left executes the plan. The control plane
on the right uses the outcome to adjust later layers within the same decoding step.

1. **Measure the gap.** At the attention boundary, the [monitor](vllm/v1/worker/gpu_model_runner.py)
   compares when the KV data arrived with when the GPU was ready to use it.
2. **Filter timing noise.** The [stability controller](vllm/v1/worker/imbalance_controller.py)
   uses three states to distinguish a brief delay from a persistent change in resources.
3. **Choose what to replay.** The [planner](vllm/v1/worker/opt_dynamic_replay.py)
   assigns a budget in blocks. For each request it can rebuild a suffix of the
   token history from saved layer inputs and reuse hidden states already on the GPU.

### Prepare the next plan early

<p align="center">
  <img src="docs/assets/adallm/fig10-speculative-planning.png" width="660" alt="Figure 10. A CPU worker prepares the plan for layer i+2 while the GPU executes layer i and the copy engine prefetches layer i+1.">
</p>

**Figure 10.** Waiting for fresh feedback before building every plan can
delay the next prefetch. While layer *i* runs and layer *i+1* loads, a CPU
worker prepares a candidate for *i+2*. The runtime can reuse a stable plan or
take the prepared candidate. Only the execution plan is speculative. Token
generation follows the normal decoding path.

### Transfer only the remaining blocks

<p align="center">
  <img src="docs/assets/adallm/fig12-segment-dma.png" width="960" alt="Figure 12. CPU packing, GPU gather through unified virtual addressing, and direct segmented DMA for the KV blocks left after replay.">
</p>

**Figure 12.** The crossed-out blocks will be recomputed. Packing the rest on
the CPU adds a preparation step, while a GPU gather kernel competes with model
computation. AdaLLM groups adjacent blocks and transfers those ranges directly.

The [full-system ablations](analysis_artifacts/rtx4090/results/ablation.csv) used
`segment`, which submits copies per range. The optional [copy-engine backend](csrc/runkv_ce/encoder.h)
implements the batch submission and pipelining shown in panel (c).
[Figure 13 measurements](analysis_artifacts/rtx4090/results/ce.csv) isolate these two optimizations.

## Paper results

<p align="center">
  <img src="docs/assets/adallm/fig14-imbalance.png" width="750" alt="Figure 14. AdaLLM has lower mean absolute compute–transfer imbalance than TightLLM for OPT-2.7B on the RTX 4090 at all four prompt lengths, with the largest gaps under I/O contention.">
</p>

**Figure 14.** Lower bars mean computation and transfer finished closer together.
For OPT-2.7B with a 1K prompt under changing I/O contention, the mean absolute
gap was **1.71 ms** with AdaLLM and **16.53 ms** with our
[TightLLM implementation](vllm/v1/worker/tightllm_ilp_planner.py).

[Layer measurements](analysis_artifacts/rtx4090/results/imbalance.csv) ·
[Response over time](analysis_artifacts/rtx4090/README.md#timing-under-contention)

The paper also reports **decode throughput gains** against the fastest of
TightLLM, KVPR and FlexGen in each setting. Each column averages 16 settings
across four models on the RTX 4090 and A800, with prompt lengths from 1K to 8K.

| Stable resources | I/O contention | Compute contention |
| :---: | :---: | :---: |
| **+4.3%** | **+26.9%** | **+85.2%** |

The [RTX 4090 archive](analysis_artifacts/rtx4090/README.md) contains
[98 inference runs](analysis_artifacts/rtx4090/results/runs.csv) and
[4,230 copy-engine trials](analysis_artifacts/rtx4090/raw/ce).
The cross-platform averages also include A800 runs outside this release.

## Reproduce Figure 14(b)

1. **Prepare the workload.** Follow the [GPU setup guide](docs/adallm_quickstart.md)
   and select the first case in the [OPT-2.7B I/O preset](configs/staged_resource_benchmark_opt_2.7b_io.json).
   It uses 32 requests, the 1K prompt setting and 128 output tokens per request.
2. **Run both systems separately.** Keep the same `segment` backend. The
   [staged experiment](docs/adallm_quickstart.md#repeat-the-io-contention-experiment)
   adds one transfer worker at step 16 and another at step 32. Only the
   TightLLM baseline needs an offline profile.
3. **Compare the logs.** In each flat layer trace, skip step 0 and null
   measurements. Average the absolute values of `imbalance_ms`. Compare with
   the [reference values](analysis_artifacts/rtx4090/results/imbalance.csv).

Without a GPU, follow the [archived-run walkthrough](analysis_artifacts/rtx4090/README.md#check-figure-14-using-the-archived-runs)
to check the same two bars from the original measurements.

The source keeps the **RunKV** name for runtime options, scripts and trace
fields. Start with the [benchmark presets](configs), [Llama 2 guide](docs/runkv_llama2.md)
or [experiment history](docs/runkv_test_history.md). See the [implementation notes](docs/adallm_quickstart.md#implementation-notes)
for the precise control and planning rules. The fork retains vLLM's
[Apache 2.0 license](LICENSE).

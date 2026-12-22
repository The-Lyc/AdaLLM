# Running AdaLLM

To check the paper's numbers without a GPU, follow the
[Figure 14 walkthrough](../analysis_artifacts/rtx4090/README.md#check-figure-14-using-the-archived-runs).
For a new experiment, build the fork, try two short requests, then
[repeat the I/O contention experiment](#repeat-the-io-contention-experiment).

## Build the fork

The short examples below were exercised on a 24 GiB RTX 4090, Linux x86-64,
Python 3.12, CUDA 12.8, PyTorch 2.11.0+cu128 and Transformers 4.57.6.
The inherited vLLM CMake configuration lists PyTorch 2.9.1 and may warn about
the version difference. Keep PyTorch and the compiled extensions in the same
environment.

Clone [The-Lyc/AdaLLM](https://github.com/The-Lyc/AdaLLM) and change into
the repository root. Install a CUDA toolkit with
`nvcc`, a compatible NVIDIA driver, Git, a C++ compiler and `uv` first.
Set `TORCH_CUDA_ARCH_LIST` for your GPU. The example targets the RTX 4090.

```bash
uv venv --python 3.12 --seed
source .venv/bin/activate

export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=8.9
export MAX_JOBS=4

uv pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements/build.txt
VLLM_TARGET_DEVICE=cuda NVCC_THREADS=1 python -m pip install -e . --no-build-isolation
python setup_runkv.py build_ext --inplace --no-copy-to-site
```

## Run two short requests

Use a local Hugging Face checkpoint directory containing a model, its config
and tokenizer. The examples use FP16 checkpoints with an 8K context limit.
The short prompts also fit native contexts. For longer workloads, check
`max_position_embeddings` against the tokenized prompt plus the output length.
The [OPT](../examples/offline_inference/context_extension.py) and
[Llama 2](../examples/offline_inference/llama2_context_extension.py) utilities
write extended checkpoints. Extending a checkpoint requires separate quality
validation.

The following settings activate feedback. The observation wrapper defaults
to a planner dry run, so keep `DRY_RUN=0` to let the budget change execution.
The dynamic path uses one GPU, eager execution, one KV group, and no cascade
attention or microbatching. The runners configure the engine for this path.

```bash
export CUDA_VISIBLE_DEVICES=0
export PLANNER=feedback DRY_RUN=0 USE_STATE_MACHINE=1 ASYNC_PLAN_BUILD=1
export REPLAY_ALLOCATION_POLICY=concentrate H2D_COPY_MODE=segment
export NUM_PROMPTS=2 PROMPT_WORDS=128 MAX_TOKENS=8 MAX_STAGING_BLOCKS=640
export OUTPUT_DIR="$(mktemp -d)"
```

Choose either model and replace its path with your checkpoint directory.

### OPT-2.7B

```bash
MODEL="$HOME/models/opt-2.7b-8k" CPU_MEMORY_GB=6 \
  python examples/offline_inference/run_opt_feedback_observation.py
```

### Llama 2 7B

```bash
MODEL="$HOME/models/Llama-2-7b-hf-8k" CPU_MEMORY_GB=8 \
  python examples/offline_inference/run_llama_feedback_observation.py
```

These settings reserve up to 6 or 8 GiB for host KV and hidden-state storage.
Allow additional memory for the process and model loading. Increase the CPU
budget or adjust the staging capacity for larger workloads.

### Inspect the feedback

1. Open the `*.flat.jsonl` file in the output directory printed by the runner.
2. Group by `step` and inspect `layer_idx`. The tested 32-layer checkpoints
   each produced 256 layer records across eight engine steps. The first layer
   has no preceding overlap interval, leaving 248 feedback observations.
3. Compare `controller_update.sm_state` and `controller_update.budget_after`
   with `replay_token_count`. The budget is a target in blocks. The token
   count measures how much work actually ran at that layer.

## Repeat the IO contention experiment

This is the 1K pair from Figure 14(b). The original run used an RTX 4090,
47.9 GiB of host memory for KV and hidden states, and three staging buffers.
Allow additional host memory for loading weights and running the benchmark.
The archived preset also uses NVIDIA Nsight Systems for the timing export.

1. **Prepare the workload.** Start in a fresh shell with the build environment
   active. Copy the [OPT-2.7B I/O preset](../configs/staged_resource_benchmark_opt_2.7b_io.json)
   to a working JSON file. Set `defaults.model` to your OPT-2.7B checkpoint
   and keep the first entry in `tests` for the 1K case. It requests 32 prompts,
   1,000 repetitions of `replay` per prompt and 128 output tokens per request.
2. **Prepare the baseline.** Set `defaults.tightllm_profile` to the
   [archived OPT-2.7B profile](../analysis_artifacts/rtx4090/raw/baselines/tightllm-opt-2.7b-8k.json)
   for the recorded setup, or profile your own testbed for a new comparison.
   Only TightLLM needs this input.
3. **Match the two runs.** Use `segment` for both transfer paths. Keep the
   preset's `concentrate` allocation for AdaLLM and `spread` for TightLLM.
   Leave pressure in `process` mode with the recorded step schedule
   `0:24,16:12,32:8`. This starts with no background transfers, then adds one
   worker at step 16 and a second at step 32. The bandwidth targets determine
   worker counts and do not guarantee a measured bandwidth.
4. **Collect the traces.** Pass your working JSON file as the positional
   argument to the existing `scripts/run_staged_resource_benchmark_batch.py`
   benchmark. Preview the settings with `--dry-run`, then omit that flag to
   run the two systems separately. The benchmark activates feedback and the
   state machine for AdaLLM. Check the run manifests and `resource_steps.jsonl`
   for each system.
5. **Measure the gap.** For each system's flat layer trace, exclude step 0
   and null `imbalance_ms` values. Average the absolute values of the
   remaining samples. The [reference table](../analysis_artifacts/rtx4090/results/imbalance.csv)
   reports 1.71 ms for AdaLLM and 16.53 ms for TightLLM. Timing varies with
   the hardware, software stack and competing workloads.

## Choose a transfer path

| `H2D_COPY_MODE` | Behavior |
| --- | --- |
| `segment` | Copy the contiguous ranges left after replay. Used by the archived full-system ablations. |
| `gather` | Pack selected blocks into a pinned CPU buffer for transfer. |
| `uva` | Use the GPU batch-copy kernel to read host blocks via unified virtual addressing. |
| `ce_pipeline` | Encode a batch of independent copy-engine commands and publish it once per layer with data to move. |

The experimental `ce_pipeline` path needs a separate extension and the pinned,
unmodified tinygrad NVK checkout. It also requires a compatible copy engine
and driver, contiguous KV layout, eager execution and sleep mode disabled.
See the [backend checks](../vllm/v1/worker/gpu_model_runner.py) and
[CE engineering notes](design/runkv_ce_pipeline_development_plan.md) before
using it. Initialization errors stop the run.

```bash
RUNKV_BUILD_TARGET=ce python setup_runkv.py build_ext --inplace --no-copy-to-site
git clone https://github.com/tinygrad/tinygrad.git "$HOME/tinygrad-adallm"
git -C "$HOME/tinygrad-adallm" checkout --detach 794d314db5f67328b86886898e30f3c6a6d21a39
export RUNKV_CE_TINYGRAD_PATH="$HOME/tinygrad-adallm"
export H2D_COPY_MODE=ce_pipeline
```

Rerun one model command above to exercise the selected backend. Set
`H2D_COPY_MODE=segment` again to use the transfer path in the archived ablations.

## Implementation notes

The following details matter when interpreting the paper and replaying traces.

- The [attention pre-hook](../vllm/v1/worker/gpu_model_runner.py) measures the
  time when the layer's data is ready minus the time when its query, key and
  value projections are ready. A positive gap favors more replay.
- The [three-state controller](../vllm/v1/worker/imbalance_controller.py)
  uses a rolling standard deviation to enter TRANSIT and checks the change in
  the window mean against a fixed threshold. STEADY can adjust by one block.
  TRACKING uses a probe and a rolling least-squares slope over up to six
  samples. Disabling the state machine selects the base feedback update,
  which estimates a two-point slope when the budget changes.
- The [planner](../vllm/v1/worker/opt_dynamic_replay.py) assigns a contiguous
  suffix to each request. It reuses overlapping hidden states on the GPU and
  fills newly selected positions from the CPU. The OPT and Llama paths run the
  replay tokens and scheduled tokens together through the decoder layer.
- A CPU worker prepares a future layer plan. Reuse depends on both the
  budget-change hint and the measured gap, so the state name alone does not
  determine plan selection. The main thread prepares attention metadata.

## Larger experiments

- [Experiment history](runkv_test_history.md) records the benchmark drivers,
  settings and historical runs.
- [Llama 2 guide](runkv_llama2.md) covers capacity sizing and TightLLM profiling.
- [Configuration presets](../configs) include machine-specific model and output
  paths. Adapt those paths before running a batch.
- The [TightLLM baseline profiler](../vllm/v1/profiling/tightllm_offline_profiler.py)
  builds hardware-dependent inputs for that baseline. The AdaLLM controller
  needs no offline profile.

# AdaLLM

**面向显存受限大模型推理的自适应 KV 缓存卸载系统，无需离线性能分析**

[English](README.md) · [快速上手](docs/adallm_quickstart.md) · [复现实验](#复现图-14b-的-1k-实验) · [RTX 4090 数据](analysis_artifacts/rtx4090/README.md)

大模型每生成一个新 token，每一层的注意力计算都要用到历史 token 的键和值（KV）。上下文越长、并发请求越多，KV 缓存占用的显存就越大。把缓存放进 CPU 内存可以省下显存，但 GPU 可能花很多时间等待数据传回来。

**AdaLLM 在解码时逐层决定从 CPU 取回多少 KV、在 GPU 上重算多少 KV。** 它基于 [vLLM](https://github.com/vllm-project/vllm) 实现，直接观察计算和传输的完成时间。其他任务开始争用 PCIe 带宽或 GPU 算力时，系统可以在线调整重算比例，无需提前测量目标机器的性能。

## 为什么多做一些计算，反而能更快？

<p align="center">
  <img src="docs/assets/adallm/fig03-recomputation.png" width="620" alt="图 3。上图传输全部 KV 时 GPU 需要等待，下图用部分重算缩短了传输时间，减少了 GPU 空闲。">
</p>

**图 3** 的上半部分中，蓝色的计算已经结束，绿色的传输还没完成，下一层只能等。下半部分把这段空闲时间用来重算一部分 KV（黄色）。这样一来，需要通过 PCIe 传输的数据变少了，下一层就能更早开始。如果 GPU 算力变得紧张，AdaLLM 则减少重算，多从 CPU 取回一些 KV。

## AdaLLM 如何在解码过程中调整？

<p align="center">
  <img src="docs/assets/adallm/fig06-overview.png" width="800" alt="图 6。GPU 计算和复制引擎分别报告就绪时间，控制器根据时间差调整重算预算，生成后续层的执行计划。">
</p>

**图 6** 左侧的数据平面负责计算和搬运，右侧的控制平面根据执行结果调整后续层的计划。即使还在生成同一个 token，系统也能对资源变化作出响应。

1. **测量时间差。** 在注意力计算入口，[监测模块](vllm/v1/worker/gpu_model_runner.py)比较 KV 到达的时刻和 GPU 准备好使用它的时刻，判断哪一侧在等。
2. **区分抖动和持续变化。** [稳定性控制器](vllm/v1/worker/imbalance_controller.py)通过稳态、过渡、跟踪三个状态，减少偶发延迟对重算预算的影响。
3. **确定重算范围。** [计划生成器](vllm/v1/worker/opt_dynamic_replay.py)按块分配重算预算。对每个请求，它可以选取历史 token 的一段连续后缀，从已保存的层输入重建 KV，并复用 GPU 上已有的隐藏状态。

### 提前准备后续层的计划

<p align="center">
  <img src="docs/assets/adallm/fig10-speculative-planning.png" width="660" alt="图 10。GPU 执行第 i 层、复制引擎预取第 i+1 层数据时，CPU 在后台为第 i+2 层准备候选计划。">
</p>

**图 10** 上半部分展示了同步规划的代价。每次等反馈到达后才开始准备计划，会推迟下一次预取。下半部分中，GPU 正在执行第 *i* 层，复制引擎正在预取第 *i+1* 层，CPU 已经在为第 *i+2* 层准备候选计划。运行时可以复用稳定的计划，也可以采用候选计划。这里提前预测的是执行计划，生成 token 的方式保持不变。

### 跳过重算块，直接搬运其余 KV

<p align="center">
  <img src="docs/assets/adallm/fig12-segment-dma.png" width="960" alt="图 12。对比 CPU 打包、GPU 通过统一虚拟寻址收集数据，以及 AdaLLM 的分段 DMA 三种搬运方式。">
</p>

**图 12** 中打叉的块会在 GPU 上重算。剩下的块分散在不同地址，先在 CPU 上打包会增加准备时间，交给 GPU 内核收集又会占用模型计算所需的算力。AdaLLM 把地址相邻的块合成连续段，直接搬运这些段。

[系统消融实验](analysis_artifacts/rtx4090/results/ablation.csv)的完整配置使用 `segment` 逐段提交。可选的[复制引擎后端](csrc/runkv_ce/encoder.h)实现了图 12(c) 中的批量提交和流水执行。[图 13 的测量数据](analysis_artifacts/rtx4090/results/ce.csv)单独展示这两项优化的效果。

## 论文结果

<p align="center">
  <img src="docs/assets/adallm/fig14-imbalance.png" width="750" alt="图 14。RTX 4090 上运行 OPT-2.7B 时，AdaLLM 在四种提示长度下的平均绝对时间差均低于 TightLLM，存在 I/O 竞争时差异更大。">
</p>

**图 14** 的柱子越低，计算与传输的完成时间越接近。右图展示了在 RTX 4090 上运行 OPT-2.7B 时，I/O 竞争发生变化的情况。在 1K 提示长度下，AdaLLM 的平均绝对时间差为 **1.71 ms**，本仓库复现的 [TightLLM](vllm/v1/worker/tightllm_ilp_planner.py) 为 **16.53 ms**。

[逐层测量结果](analysis_artifacts/rtx4090/results/imbalance.csv) · [时间差随负载的变化](analysis_artifacts/rtx4090/README.md#timing-under-contention)

论文还比较了解码吞吐量。每个配置先与 TightLLM、KVPR 和 FlexGen 中吞吐量最高的系统比较，再对每种环境下的 16 个配置等权平均。实验覆盖 RTX 4090 和 A800 上的四个模型，以及 1K 到 8K 四种提示长度。

| 资源稳定 | I/O 竞争 | 计算竞争 |
| :---: | :---: | :---: |
| **+4.3%** | **+26.9%** | **+85.2%** |

本次公开的 [RTX 4090 数据](analysis_artifacts/rtx4090/README.md)包含 [98 次推理实验](analysis_artifacts/rtx4090/results/runs.csv)和 [4,230 条复制引擎测量](analysis_artifacts/rtx4090/raw/ce)。表中的跨平台平均提升还包含 A800 的结果，本次没有发布 A800 原始数据。

## 复现图 14(b) 的 1K 实验

1. **准备负载。** 按[编译与推理指南](docs/adallm_quickstart.md)准备单卡环境，选取 [OPT-2.7B I/O 配置](configs/staged_resource_benchmark_opt_2.7b_io.json)中的第一组参数。使用 32 个请求、1K 提示长度设置，每个请求生成 128 个 token。
2. **分别运行两个系统。** AdaLLM 和 TightLLM 都使用 `segment` 搬运 KV。按[分阶段实验步骤](docs/adallm_quickstart.md#repeat-the-io-contention-experiment)，在第 16 步和第 32 步各增加一个后台传输进程。只有 TightLLM 需要离线性能参数。
3. **对照结果。** 分别打开两份逐层日志，跳过第 0 步和空值，对每个 `imbalance_ms` 先取绝对值再求平均，与[参考结果](analysis_artifacts/rtx4090/results/imbalance.csv)对照。

没有 GPU 也可以按[原始数据核对步骤](analysis_artifacts/rtx4090/README.md#check-figure-14-using-the-archived-runs)，用已公开的两份日志复算这组柱高。

源码、脚本及日志字段保留了 **RunKV** 这一项目早期名称。当前控制器和计划选择规则见[实现说明](docs/adallm_quickstart.md#implementation-notes)。更多用法见[实验预设](configs)、[Llama 2 中文指南](docs/runkv_llama2.md)和[实验记录](docs/runkv_test_history.md)。本项目沿用 vLLM 的 [Apache 2.0 许可证](LICENSE)。

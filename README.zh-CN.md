# AdaLLM

**面向显存受限大模型推理的自适应 KV 缓存卸载系统，无需离线性能分析**

[English](README.md) · [快速上手](docs/adallm_quickstart.md) · [RTX 4090 实验数据](analysis_artifacts/rtx4090/README.md) · [运行索引](analysis_artifacts/rtx4090/results/runs.csv)

AdaLLM 基于 [vLLM](https://github.com/vllm-project/vllm)，在解码过程中**逐层调整 KV 传输与重算的比例**。当 CPU 到 GPU 的传输跟不上计算时，系统在 GPU 上重算更多历史 KV。当 GPU 计算资源紧张时，系统从 CPU 取回更多 KV。控制器直接使用运行时的计时反馈，无需提前测量目标机器的性能。

## 论文贡献

| 机制 | 工作方式 |
| --- | --- |
| [逐层闭环反馈](vllm/v1/worker/opt_dynamic_replay.py) | 在注意力计算入口测量数据就绪与计算就绪的时间差，动态调整重算块数，为每个请求选取连续的历史 token 后缀。 |
| [稳定性控制](vllm/v1/worker/imbalance_controller.py) | 通过稳态、过渡和跟踪三个状态，区分短时抖动与持续的资源变化，减少不必要的预算调整。 |
| [投机式计划构建](vllm/v1/worker/gpu_model_runner.py) | GPU 执行当前层时，CPU 后台线程提前准备后续层的重算计划。分配稳定时可复用已有工作，主线程完成注意力元数据的构建。 |
| [分段 DMA](csrc/runkv_ce/encoder.h) | 跳过需要重算的块，直接搬运剩余的连续 KV 范围。可选的复制引擎后端支持按层批量提交，让独立拷贝流水执行。 |

## 动态资源竞争下的表现

![RTX 4090 上 OPT-2.7B 的逐层时间差。在第 16、32 步加入竞争进程后，AdaLLM 的平均时间差比 TightLLM 更接近零。](docs/assets/adallm/feedback.svg)

左图展示 I/O 竞争，右图展示 GPU 计算竞争。每个点是 31 个层边界的平均时间差。正值表示 GPU 在等数据，负值表示计算完成得更晚。图中对比了 AdaLLM 和[本仓库复现的 TightLLM](vllm/v1/worker/tightllm_ilp_planner.py) 的前 48 个引擎步，在第 16 步和第 32 步各增加一个竞争进程。

[每次运行的全部 143 步](analysis_artifacts/rtx4090/results/feedback.csv) · [I/O 竞争原始记录](analysis_artifacts/rtx4090/raw/throughput/opt-2.7b/io/1k) · [计算竞争原始记录](analysis_artifacts/rtx4090/raw/throughput/opt-2.7b/sm/1k)

## 论文结果

论文在 RTX 4090 和 A800 上评估了四个模型和 1K 至 8K 四种提示长度。每个配置先与 TightLLM、KVPR 和 FlexGen 中吞吐量最高的系统比较，再对每种环境下的 16 个配置等权平均，得到以下**解码吞吐量提升**。

| 资源稳定 | I/O 竞争 | 计算竞争 |
| :---: | :---: | :---: |
| **+4.3%** | **+26.9%** | **+85.2%** |

本次公开的是 [RTX 4090 数据](analysis_artifacts/rtx4090/README.md)，包含 **98 次推理实验**和 **4,230 条复制引擎微基准测量**。[系统消融实验](analysis_artifacts/rtx4090/results/ablation.csv)中的完整配置使用 `segment` 逐段传输。[复制引擎微基准](analysis_artifacts/rtx4090/results/ce.csv)单独测量了批量提交和流水执行的影响。论文跨平台的平均提升还包含 A800 的结果。

## 在 CPU 上复算

只需 Git 和 Python 3.10 或更高版本。脚本会核对原始文件的校验值，重新计算各项指标并比对已提交的表格。无需模型权重、CUDA 或第三方 Python 包。

```bash
git clone https://github.com/The-Lyc/AdaLLM.git
cd AdaLLM
python3 analysis_artifacts/rtx4090/reproduce.py
```

[解码吞吐量](analysis_artifacts/rtx4090/results/throughput.csv) · [平均绝对时间差](analysis_artifacts/rtx4090/results/imbalance.csv) · [规划稳定性](analysis_artifacts/rtx4090/results/planning.csv) · [校验值](analysis_artifacts/rtx4090/SHA256SUMS)

## 在 GPU 上运行

[编译与推理指南](docs/adallm_quickstart.md)提供了 [OPT-2.7B](docs/adallm_quickstart.md#opt-27b) 和 [Llama 2 7B](docs/adallm_quickstart.md#llama-2-7b) 两个单卡示例，开启反馈控制、状态机和异步规划。使用观测脚本时，需要设置 `DRY_RUN=0` 才会将反馈决策应用到实际执行中。

源码、脚本及日志字段保留了 **RunKV** 这一项目早期名称。当前控制器和计划选择规则见[实现说明](docs/adallm_quickstart.md#implementation-notes)。更多用法见[实验预设](configs)、[Llama 2 中文指南](docs/runkv_llama2.md)和[实验记录](docs/runkv_test_history.md)。本项目沿用 vLLM 的 [Apache 2.0 许可证](LICENSE)。

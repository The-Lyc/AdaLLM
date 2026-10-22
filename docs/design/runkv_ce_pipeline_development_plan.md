# RunKV CE Pipeline 开发计划

状态：三个阶段的首版实现已完成；已定位并修复 GRCE 调度造成的端到端性能退化。RTX 4090 上的反馈、缓存重建、关闭异常和同配置性能对照见下文记录。首版不支持 sleep mode。日期：2026-10-21。

将已验证的动态批量 CE prototype 实现为 RunKV 的 KV H2D 组件，用一次批量提交承接每层的离散搬运请求，并通过 CE pipeline 推进独立 copy。组件接入后继续使用 RunKV 的逐层预取、replay skip、GPU staging buffers 和反馈计时。

首版以机制完整、执行正确、能够在真实推理中异步运行为完成标准。性能作为实验记录，不设置相对 segment DMA 的加速比门槛。论文中的机制描述应对应实际执行的命令、依赖和完成协议。

## 首版范围

复用 prototype 的 CE 命令编码和发布路径，以及固定版本 tinygrad NVK 的内存和设备初始化；COPY 通道由本地适配器显式选择非 GRCE 的异步引擎。新增工作包括 CUDA 内存共享、CUDA stream 排序、独立 COPY 通道和 mapper 接入。

| 项目 | 首版选择 |
| --- | --- |
| 后端名称 | `h2d_copy_mode="ce_pipeline"`，保留现有模式用于对照 |
| 执行环境 | Linux x86_64、单 worker 单 GPU、先锁定 prototype 已验证的 RTX 4090 和驱动组合 |
| 执行模式 | Eager、单 KV group、标准连续 KV 布局，沿用默认三个 GPU staging buffers |
| 生命周期范围 | 支持正常关闭、异常退出和 KV cache 重建；不支持 sleep mode，要求 `enable_sleep_mode=False` |
| 数据范围 | KV H2D；HS H2D 和 dirty KV D2H 沿用现有实现 |
| 批次边界 | 每层一个 batch，包含该层所有 K/V 搬运范围 |
| CPU 路径 | Python 初始化资源，C++ 动态编码、发布命令和衔接 CUDA stream |
| COPY 调度 | 查询引擎能力，选择支持 SYSMEM 的非 GRCE、非 decompression COPY engine；TSG、FIFO、CE object 显式绑定同一引擎，无合格引擎时报错 |
| 资源复用 | 固定小池保存命令和信号，完成后复用；提交函数不逐批等待搬运结束 |

通用驱动兼容、完整 RM/UVM C++ 移植、复杂并发调度、CUDA Graph、多 GPU 和 sleep/wake 支持留到后续。首版不新增数据打包或 GPU scatter。自建 CUDA VMM staging allocation 不会自动纳入现有 `CuMemAllocator` 的 sleep/wake 生命周期，因此选择 `ce_pipeline` 且开启 sleep mode 时必须在创建 CE 资源前拒绝配置。

## 已有实现与接入边界

[设计及测试索引](/home/lyc/inference/cuda_val/h2d_ce_pipeline_design_index.md) 和 [prototype](/home/lyc/inference/cuda_val/h2d_raw_ce_probe.cpp:67) 已提供以下可复用实现：每批重新编码源地址、目的地址和长度；首条 copy 使用 `NON_PIPELINED`，后续独立 copy 使用 `PIPELINED`；集中发布 GPFIFO、更新 GPPut 和写 doorbell；批末 flush 并写完成信号。测试已经校验自管 buffer 的搬运结果。

现有 prototype 的源和目的内存均由 NVK 管理，提交函数随后轮询等待完成。真实 CUDA allocation 共享、独立异步 stream 组合、固定 slot 池、模型接入和关闭等待均已完成验证；各阶段记录区分实机证据、故障注入与未验证边界。

RunKV 的替换点是 [PagedBlockMapper.load_layer_async](/home/lyc/inference/vllm-RunKV/vllm/v1/worker/gpu_model_runner.py:1009) 中的 [segment copy 循环](/home/lyc/inference/vllm-RunKV/vllm/v1/worker/gpu_model_runner.py:1187)。保留现有逻辑：

- 按 logical block ID 分配 staging slot，过滤 replay skip，并合并连续范围。
- 用 `layer_idx % num_buffers` 选择目的 buffer。
- 记录 load start/ready events、实际加载 block 数和有效字节数。
- 由 compute stream 等待 load-ready，并由反馈控制器使用 CUDA events 计算 imbalance。

连续段仍作为减少命令数量的优化。标准 `[2, blocks, ...]` 布局中，每段分别生成 K、V 两条 copy；源和目的 outer stride 分开计算，不能将 K/V 直接视为一段连续数据。目的地址取真实 `dst_slot`，保留 skip 留下的孔洞。

## 组件组织

每个 runner/device 持有一个 `CePipelineAsyncBackend`，管理 channel、注册的内存、命令 buffer 和完成信号；第一阶段的 `CePipelineBackend` 保留为同步诊断入口。mapper 将 logical segments 转换成 view-relative 字节范围列表，Python 热路径不再逐段创建 tensor slice。

```text
mapping + skip
    → Segment[src_block, dst_slot, block_count]
    → Range[src_byte_offset, dst_byte_offset, nbytes]
    → CePipelineAsyncBackend.enqueue(..., load_stream)
    → C++ 编码并批量发布 CE 命令
    → 完成依赖回到 load_stream
    → 原有 load-ready event
```

当前异步组件接口如下；`ranges` 已展开 K/V outer slices，偏移单位为字节。`CeTicket.query()` 判断信号是否已被 CUDA 越过对应 wait；下游 compute/D2H 的完成仍由最后使用事件单独证明。

```python
backend = CePipelineAsyncBackend(
    device,
    tinygrad_path=tinygrad_path,
    max_copies=max_copies,
    pool_depth=3,
    timeout_s=timeout_s,
    close_timeout_s=close_timeout_s,
)
src_handle = backend.register_host_storage(cpu_storage)
gpu_storage = backend.allocate_staging(nbytes)

ticket = backend.enqueue(
    src_handle, gpu_storage, ranges, load_stream, layer_idx=layer_idx
)
backend.reap_completed()
# runner 先停止新工作，传入旧 cache 的最后使用事件和全部使用 streams。
backend.close(
    last_use_events=last_use_events,
    last_use_streams=[compute_stream, load_stream, offload_stream],
    timeout_s=close_timeout_s,
    release_views=runner_release_views,
    worker_failed=False,  # forward/初始化异常时为 True，保留退出监督与 FIFO lease
)
```

`enqueue` 返回时完成命令提交和 CUDA stream 依赖的排队。调用者随后在同一 stream 记录 ready event。组件保留源和目的 allocation 的有效引用，直到在途工作结束。`close` 的 drain 必须覆盖 raw completion、信号 retirement 以及 runner 传入的 CUDA 最后使用事件；仅 raw CE 完成不构成释放 staging allocation 的条件。第三阶段规定关闭顺序和 tensor owner 的释放边界。

## 第一阶段 打通真实内存共享

先完成独立互操作程序，允许 CPU 等待，以便分别定位内存共享和 stream 排序问题。此阶段不接入完整模型。

CPU KV cache 继续由 PyTorch 持有。使用 NVK 对已有页的注册能力，映射完整、页对齐的 owning storage，记录 tensor view 相对 storage 的偏移。注册对象只解除 NVK 映射和注册；不得用 prototype 的普通释放路径去 `munmap` 或释放 PyTorch 所有的内存。若现有 pinned storage 无法满足映射对齐要求，再为 CPU cache 增加专用 backing allocation。

GPU 侧优先尝试让 CUDA 与 raw channel 分别映射同一块 VRAM，只调整少量 staging buffers 的分配入口：

1. 在 PyTorch 当前 CUDA context 下，用 CUDA VMM 创建支持 POSIX FD 导出的 allocation，并完成 CUDA VA 映射和访问权限设置。
2. 导出 FD，先用 RM `GET_EXPORT_OBJECT_INFO` 检查其对象和设备信息，再尝试 `IMPORT_OBJECTS_FROM_FD` 导入。
3. 复用 tinygrad 的 RM/UVM 映射逻辑，为导入对象建立 raw channel 的 GPU VA alias。
4. 将 CUDA VA 包装成 torch tensor，供现有 attention 和 D2H 使用；raw CE 填写自己的 alias 地址。allocation owner 覆盖所有 tensor views 的生命周期。

CUDA shareable FD 与该 RM 导入接口已在下述 RTX 4090/驱动组合通过实测，采用上述 CUDA VMM → RM import → UVM alias 路线。其他设备或驱动组合仍需独立验证；若不兼容，先定位并确定内存适配路线，再继续第二阶段，不引入每层额外 staging copy 来绕过共享问题。不能默认把任意 `tensor.data_ptr()` 当作 raw channel 中有效的地址。

完成条件：使用真实 pinned source，经 raw CE 写入共享 staging buffer，CUDA kernel 通过 CUDA 地址全量核验；再验证 CUDA 对该 buffer 的读写和现有 D2H。覆盖 storage offset、K/V 两个 outer slices、重复覆盖和显式释放。记录唯一采用的 allocation/mapping 路线。

### 第一阶段实施与复现记录（2026-10-21）

已实现 [Python backend](/home/lyc/inference/vllm-RunKV/vllm/v1/worker/runkv_ce_pipeline.py)、[native 扩展](/home/lyc/inference/vllm-RunKV/csrc/runkv_ce/bindings.cpp) 和 [独立互操作探针](/home/lyc/inference/vllm-RunKV/examples/offline_inference/probe_runkv_ce_interop.py)。接口为 `register_host_storage(tensor)`、`allocate_staging(nbytes)`、`copy_sync(src, dst, ranges)` 和 `close()`；`ranges` 中的源偏移相对注册 tensor view，目的偏移相对 staging allocation，单位均为字节。

| 环境/配置 | 实测值 |
| --- | --- |
| 系统、GPU、驱动 | Linux x86_64；NVIDIA GeForce RTX 4090；595.91.07 |
| CUDA/PyTorch | CUDA Toolkit 12.8（`/usr/local/cuda`）；PyTorch `2.11.0+cu128`；`.venv/bin/python` |
| tinygrad | 未修改的 commit `794d314db5f67328b86886898e30f3c6a6d21a39`，实测 checkout 为 `/tmp/runkv-ce-tinygrad` |
| 内存路线 | PyTorch pinned owning storage → NVK host 注册；CUDA VMM POSIX FD → RM VIDMEM import → 独立 UVM GPU alias |
| FD 对象检查 | `device_instance=0`、`gpu_instance_id=4294967295`、`max_objects=1`；CUDA/NVK UUID 匹配 |
| 探针期限 | 宿主 60 秒；同步 copy/CUDA 等待 5 秒；3 轮重复覆盖 |

第一阶段初次验证返回 `status=passed`、`stage=complete`、子进程退出码 `0`，10 项检查全部通过：同 storage 两个 view 复用 raw 映射、64 字节 storage offset、source gaps/destination holes、K/V 不同 outer stride、重复 CE 覆盖后的 CUDA 全量比较、CUDA 读写、现有 `runkv_kernels.batch_copy_blocks` D2H、解除注册后 CPU source view 仍可读写、关闭 backend 后 CUDA tensor view 仍可读写，以及幂等关闭。最终构建补充最后 view 释放检查后为 12 项，见最终验收记录。

本次使用 65536 字节、4096 字节页对齐的 PyTorch pinned owning storage；source view 为 float32 `[2, 9, 16]`，destination 为 `[2, 7, 16]`。每个 outer slice 复制 `(src_block, dst_slot, block_count) = (0, 0, 1), (3, 2, 2), (8, 6, 1)`；每批共 6 条数据 copy、512 字节有效数据、288 字节命令，一次 doorbell。三轮记录如下，微秒数仅作为该小规模正确性探针的观测，不构成推理性能结论。

| 轮次 | build µs | submit µs | raw 完成总耗时 µs | GPU µs | doorbells |
| --- | --- | --- | --- | --- | --- |
| 1 | 2.024 | 2.154 | 14.848 | 2.496 | 1 |
| 2 | 2.144 | 2.374 | 7.203 | 1.152 | 1 |
| 3 | 1.794 | 1.814 | 6.382 | 1.152 | 1 |

复现时先准备上述固定 commit 的干净 tinygrad checkout。以下命令在仓库根目录执行；除构建目标外未设置额外 CUDA 或 cache 环境变量。完整探针还要求现有 `runkv_kernels` 扩展可导入；若尚未构建，先运行普通 `setup_runkv.py build_ext --inplace --no-copy-to-site`。

```bash
RUNKV_BUILD_TARGET=ce .venv/bin/python setup_runkv.py build_ext --inplace --no-copy-to-site
.venv/bin/python -m pytest --noconftest \
  tests/v1/kv_offload/test_runkv_ce_pipeline.py \
  csrc/runkv_ce/tests/test_native.py -q
.venv/bin/python examples/offline_inference/probe_runkv_ce_interop.py \
  --tinygrad /tmp/runkv-ce-tinygrad --device 0 --repeats 3 --timeout 60 \
  --json-output /tmp/runkv-ce-interop-stage1.json
```

第一阶段初次验证的 Python 范围校验/宿主监督与 native 编码/队列测试合计 `29 passed, 38 subtests passed`（1.71 秒）。覆盖 view 边界、目的重叠、64 位溢出、32 位 copy 长度拆分、容量限制、发布前拒绝、同步 ring 回绕、超时后禁止复用并保留 owner、空批、sleep mode 提前拒绝和探针失败诊断。这些 CPU 测试不能替代 GPU 互操作探针。GPU 探针必须在可访问 NVIDIA 设备节点的进程中执行；本次受限 sandbox 看不到 GPU，获得设备访问后运行通过，无 GPU 时探针明确返回失败。

实机调试确认了一个 UVM 初始化对象的生命周期要求：用于设备枚举的首个 `NVKIface` 持有 secondary UVM MM-initialization fd，若枚举后立即释放该临时对象，首批 raw copy 会超时。backend 现持有该初始化对象，修复后上述三轮复制及完整释放检查通过。后续修改初始化或关闭逻辑时须重跑完整探针，不能只检查 FD 导入成功。

第一阶段仍是独立子进程内的同步诊断：`copy_sync` 等待完成，探针可使用 CUDA 同步；这不证明异步 stream 前进性、slot retirement 或真实推理安全。`close()` 释放该 backend 的 host 注册、导入 alias、命令/信号资源和 allocation 引用；tinygrad 的进程级 NVK device/channel 由探针子进程退出回收。CUDA allocation 随最后一个 tensor view 释放。第二阶段的独立异步和故障验证另见下文；runner 的多 stream 关闭、重建与模型执行验证属于第三阶段。

## 第二阶段 接通异步提交和 CUDA stream

从 `raw_ce_run` 中分离编码、发布与完成观察，复用已测的 copy 编码、CPU 发布屏障和批末完成命令。给命令编码器补充 HOST semaphore acquire；CUDA 侧使用 stream memory operations 建立双向依赖。

每个信号分别保存 CPU 地址、CUDA device address 和 raw channel address。使用双方可访问的 mapped host memory，并验证可见性。每批的执行顺序为：

```text
CUDA load_stream
  此前的 HS cpu_fill
  wait_event(buffer_release)
  record(load_start)
  write gate = generation
             ↓
raw channel
  HOST acquire gate
  第一条数据 copy NON_PIPELINED
  后续独立 copy PIPELINED
  批末 SYS flush + release done = generation
             ↓
CUDA load_stream
  wait done >= generation
  原有 throttle
  record(load_ready)
             ↓
CUDA compute_stream
  wait_event(load_ready)
  KV write / replay / attention
```

CUDA write 使用正常 fence 语义，raw acquire 使用适配目标 GPU 的 HOST 命令和可切换等待方式。保留已有 CUDA producer/consumer events，并独立测试等待组合的前进性和缓存可见性；不把额外 remote-write flush flag 当作所有平台都支持的默认设置。

固定命令/信号 slot 池即可承接首版需求，初始可用三个 slot。当前动态 replay 路径会在层边界等待用于反馈的 CUDA events，但每次提交仍需检查 slot 是否可回收，不能依赖某个调用顺序恰好使它完成。池满时等待最早可回收项，不引入通用调度器。

每个命令 slot 的容量在初始化时按最大 staging block 数和最坏碎片数确定，不能按平均 segment 数或 prototype 默认的 4096 条 copy 分配。标准 K/V 布局中，`S` 个 segment 至少产生 `2 * S` 条数据 copy；长度超过 `LINE_LENGTH_IN` 的 32 位上限 `0xffffffff` 时，还需拆成多个不重叠的 copy。源/目的偏移、字节数、拆分后的 copy 数和命令容量统一使用带溢出检查的 64 位计算。可用逐 block 分别搬运 K/V、再按长度上限拆分的命令数作为保守容量上界。

首版保持每层一个 GPFIFO entry、一次 GPPut 更新和一次 doorbell 发布。每个 slot 按 `4 * (9 * N_max + H)` 字节预留命令空间，其中 `N_max` 为上述最大数据 copy 数，`H` 包含 HOST acquire、完成信号及实际启用的时间戳等控制命令字数。保留 prototype 的 `N <= 65500`、单 entry 命令字数 `< 2^21` 及命令地址范围/对齐检查；配置的最坏容量超出这些限制时，初始化明确报错并提示调整 `max_staging_blocks`。后续若扩展为多个 GPFIFO entry，需另行验证整批发布和 ring 容量，首版不在热路径自动扩容或拆成多次提交。

`enqueue` 在向 CUDA 排入本批 gate/write、done/wait 或发布任何 GPFIFO entry 前，必须完成整批校验、命令编码和资源预留：检查 storage/view 边界、实际 dst slots、目的范围不重叠、拆分长度、slot 容量和 ring 空闲条目。任一检查失败都不发布部分批次，也不留下等待不存在完成信号的 CUDA wait。ring 条目同样要确认已被消费后才复用，不能只检查命令 slot。开始排入 CUDA 依赖后若 CUDA API 或 raw 发布失败，按在途故障处理，不将其当作可安全重试的参数错误。

命令 buffer 至少等 raw completion 后复用；信号 slot 等 CUDA 已越过对应 wait 后复用，可以用 wait 后的 retirement event 判断。generation 跨 step 递增，不能直接使用 layer index 作为完成序号。长时间运行需正确处理序号回绕，或在 drain 后安全重置。

CE 模式下，反馈、step-end D2H、slot 回收和关闭等依赖 CE 的 host 等待统一采用 CUDA event `query()` / raw done 查询、单调时钟 deadline 和 channel 错误检查；保留原有同步语义，但不能先调用无期限 `Event.synchronize()` 再检查 backend 超时。批次期限从提交开始计时，包含等待 producer/gate 的时间，不能因重复查询而重置。等待期限和关闭宽限须可配置并写入运行记录；错误信息包含 batch generation、layer、slot、gate/done 状态和 channel 错误。

真实推理 worker 还需由不依赖其执行线程的宿主监督执行进度和期限，覆盖未进入查询循环或 CUDA/驱动调用本身阻塞的情况。宿主收到失败或发现超时后停止调度，关闭宽限届满仍未退出时终止故障 worker 进程；不能依赖同一线程进入 `reap_completed()` 或 `close()` 才触发故障处理。该监督必须覆盖实际使用的单 worker 执行入口，不能仅依赖未实现 timeout 的 RPC 参数。GPU 探针也在独立进程中运行并设置宿主超时。

已开始排入依赖或发布命令的批次出错时报告 worker 失败，确认工作停止前保留在途资源，不伪造完成信号或切换 segment 重发。关闭超时不视为 drain 成功，不在故障进程内强行解除仍可能被 GPU 访问的映射。

完成条件：人为延迟上游 producer，确认提交已经返回而 consumer 尚未执行；放行后逐字节核验。反复读旧值、CE 覆盖、CUDA 读新值，并循环超过 slot 池深度。覆盖命令容量临界值、超限拒绝和超长范围拆分；无法实际分配的大范围可用编码器测试检查拆分和边界。超限或非法范围必须在发布前失败，下一次合法提交仍能正常完成。故意不放行 gate 或不写 done，验证有界报错且没有提前回收资源。测试期间不能用逐批全局同步掩盖缺失的依赖；原有反馈同步改用上述有界等待，仍保持相同的测量完成点。

### 第二阶段实施与复现记录（2026-10-21）

已实现 `CePipelineAsyncBackend`/`CeTicket`、HOST acquire 与 CUDA stream memory operations 双向桥接、固定命令/信号池、GPGet 空闲检查、channel error notifier 查询和独立 [worker watchdog](/home/lyc/inference/vllm-RunKV/vllm/v1/worker/runkv_ce_watchdog.py)。初始化监督至少保留 30 秒，批次、完整单步 forward 与 host 等待使用 `ce_timeout_s`，关闭及终止宽限使用 `ce_close_timeout_s`；不能将很短的批次 deadline 直接用作冷初始化期限。完整 forward 的期限覆盖没有 CE ticket 的 all-skip/无 dirty 路径；较长 prefill 需要相应配置该期限。`enqueue` 空范围返回 `None`，调用者仍负责 buffer reuse wait 和 ready event。

[异步探针](/home/lyc/inference/vllm-RunKV/examples/offline_inference/probe_runkv_ce_async.py) 在第一阶段相同 GPU/驱动/tinygrad 组合通过以下实机验证。正向运行使用 3 个 slot、12 批不同且预先准备的 pinned source views，另提交第 13 批用于延迟 consumer 的关闭检查。先预热 CUDA 比较和 `_sleep` kernel，再人为延迟 producer；避免首次 kernel 加载引起的隐式 host 阻塞削弱池满测试。每批比较结果留在 GPU，全部 consumer 完成后才读取；没有逐批全局同步。

| 场景 | 观测结果 |
| --- | --- |
| 异步返回与 consumer 排序 | 首次 Python `enqueue` 返回约 126.94 µs；producer、load-ready 及已排队 consumer 都仍未完成 |
| 池满与复用 | producer 放行前明确观察到 3 个 slot 同时在途；12 批全量 CUDA 比较通过，generation 为 1–12，复用 buffer 前等待上一 consumer release |
| 实际命令 | 每批 6 条 data copy、312 字节命令、1 次 doorbell；比第一阶段多出 HOST acquire 控制命令 |
| raw 与 consumer 分离 | 第 13 批 raw/load retirement 已完成而 consumer 仍在 `_sleep`；`close` 等待所有 stream 尾事件约 382.97 ms，返回后数据正确且保留的 tensor view 可继续访问 |
| gate deadline | 有限长 producer 在 50 ms 批期限内不放行，约 49.87 ms 观察到 `generation=1, layer=700, slot=0, gate=0, done=0, raw_done=False, retired=False` 错误；关闭拒绝释放在途资源，producer 最终放行后数据仍正确 |
| 宿主强制超时 | 子进程实际阻塞于 CUDA `ready.synchronize()` 时，独立宿主在 3 秒后终止并回收进程组；实测 3.068 秒、子进程 `-9`、入口退出码 `124`，报告保留 `intentional_unbounded_cuda_wait` 阶段 |

正向探针 11 项检查通过。gate 故障探针 4 项检查通过，`status=passed` 只表示预期失败与资源保留断言成立，backend 仍处于失败状态。该诊断子进程临时记录 SIGTERM，以便保存 query 错误并观察有限 producer 最终完成；独立 watchdog 的后续 SIGKILL 保底仍有效。宿主超时探针按预期输出 `status=timed_out`，不将被终止的 worker 标成正常完成。

```bash
.venv/bin/python examples/offline_inference/probe_runkv_ce_async.py \
  --tinygrad /tmp/runkv-ce-tinygrad --device 0 --timeout 90 \
  --json-output /tmp/runkv-ce-async-pipeline.json
.venv/bin/python examples/offline_inference/probe_runkv_ce_async.py \
  --tinygrad /tmp/runkv-ce-tinygrad --device 0 --case gate_timeout \
  --fault-timeout 0.05 --fault-delay-cycles 8000000000 --timeout 90 \
  --json-output /tmp/runkv-ce-async-gate-timeout.json
# 此故障注入命令预期退出码为 124，报告 status=timed_out。
.venv/bin/python examples/offline_inference/probe_runkv_ce_async.py \
  --tinygrad /tmp/runkv-ce-tinygrad --device 0 --case host_timeout \
  --batch-timeout 10 --fault-delay-cycles 16000000000 --timeout 3 \
  --json-output /tmp/runkv-ce-async-host-timeout.json
```

[异步生命周期 CPU 测试](/home/lyc/inference/vllm-RunKV/tests/v1/kv_offload/test_runkv_ce_async.py)覆盖 raw completion 与 signal retirement 的区别、ticket 在资源释放后仍可查询、批 deadline 不因查询而刷新、channel/query 错误传播、event wait 中检查 ticket 失败，以及 watchdog 选择最早未完成批期限。独立 watchdog 和资源测试另覆盖持有 Python GIL 的阻塞调用、SIGTERM/SIGKILL、monitor 退出、初始化对象保活及异常关闭；最新汇总应使用同一次构建后的完整 CPU 回归。

上述结果建立了独立组件的异步机制。第三阶段已补齐真实模型反馈和 step-end 路径的 gate/done 故障注入、缓存重建和异常退出验证，见最终验收记录。done 注入通过将真实 raw completion 重定向到备用地址，使被等待的 done 始终不写入；这不是硬件 channel 故障注入。真实 GPU/RM 硬件故障仍未诱发，notifier 的错误传播由 native/CPU 测试覆盖。

## 第三阶段 替换 RunKV 搬运调用

在 mapper 的 H2D dispatch 中增加 `ce_pipeline` 分支，向组件传入现有 segments、实际目标 slots、layout 和 load stream。维持当前逐层预取时机，每层集中提交；不等待更多层来扩大 batch。

GPU staging 初始化清零也要有明确的完成依赖，首次 raw CE 使用前需等待初始化结束。HS H2D 继续位于同一 load stream，CE 完成桥接回该 stream 后再记录 ready event，因此反馈控制器仍可使用现有事件计算 imbalance。

接入时补齐两项 buffer 边界：

- 按 buffer slot 记录 `buffer_release_event`。有 dirty D2H 时取 D2H 完成事件；无 dirty D2H 时取计算最后使用该 buffer 的事件。CE 模式在复用前始终等待 release。现有 `flush_layer_async` 的 dirty 为空分支需要相应调整。
- 全部 block 被 skip 时省去 CE push，仍建立 buffer reuse wait 和 ready event，保证随后 replay 写入的安全。沿用默认三个 staging buffers，首版要求至少两个。

增加 runner 显式关闭入口，在 worker shutdown、forward 异常退出和 KV cache 重建时执行同一关闭契约：

1. 停止向旧 cache 提交新的 forward、预取和回写，并停止 backend 接收新批次；不能一边 drain 一边产生新的使用者。
2. runner 在实际使用旧 cache 的 compute、load、offload streams 上记录尾事件，连同各 buffer 的最终 release event 交给关闭流程。尾事件必须覆盖异常发生在 `flush_layer_async` 或 release event 记录之前的已提交工作；无 dirty、空 CE batch 也不能省略对应 CUDA 使用的等待。
3. 使用第二阶段的有界等待，确认 raw completion、所有信号 slot 的 retirement 以及上述 CUDA 事件全部完成。load-stream retirement 仅用于信号回收，不能替代 attention 或 D2H 的最后使用事件。
4. drain 成功后才解除 raw channel 的 alias/host 注册并释放组件持有的引用。CUDA VA、VMM allocation 及其所需 handle 由 tensor storage 的共享 owner 持有，只有 GPU 使用已结束且最后一个 tensor/view 引用释放后才销毁；`close` 不强制使仍存活的 views 失效。超时或失败按 worker 故障路径处理，不继续在该 worker 中重建 cache。
5. CUDA signal host 注册通过显式 `close()` 注销，检查 drain、unregister、context pop/release 的结果；任何错误都向上传播并保留仍持有的资源，不能依赖吞掉错误的析构后再释放信号页。forward/初始化异常即使 drain 成功，也保持 watchdog 和 FIFO lease 至进程退出，覆盖 traceback 仍持有 CUDA views 时的延后析构。

正常 step-end 的回写同步不能替代上述关闭契约，因为异常退出可能尚未执行该同步。源注册按底层 storage 去重，初始化按 GPU UUID 匹配 CUDA 与 NVK 设备。

配置、CLI 和现有实验脚本统一接受 `ce_pipeline`，并接入实际 worker 的执行期限、关闭宽限和宿主监督。首版范围检查必须拒绝 `enable_sleep_mode=True`，也不得在运行时进入 sleep/wake 路径。显式选择该模式而初始化失败时给出错误，运行记录必须反映真实执行的后端。

完成条件：先固定 plan 和 skip，与原路径比对 KV 和输出，再开启反馈控制器完成 prefill 和多步 decode。覆盖单请求、并发、请求退出、不同 replay skip，以及跨 step 的 D2H→CPU cache→H2D；确认 ready events、反馈计时和 throttle 仍正常工作。在真实 worker 的反馈和 step-end 路径注入 gate 不放行、done 不写入的故障，确认在设定期限和关闭宽限内报告失败并退出。人为延迟 CUDA consumer/D2H，在 raw 已完成时立即关闭或重建，包含异常导致 release event 尚未记录的情况，确认不提前释放；保留 tensor view 时验证 CUDA owner 仍存活，最后一个 view 释放后资源可回收。验证 sleep mode 配置在 CE 资源创建前被拒绝。

### 第三阶段实施记录（2026-10-21）

已接入 mapper、runner、worker shutdown 和 CLI/实验入口。CE CPU backing 通过 padded pinned owner 和对齐的 `frombuffer` storage 保证完整页注册，逻辑 tensor 长度保持原值；这是缓存重建时复用 pinned allocator 小块所必需的，不能依赖 `torch.empty(..., pin_memory=True)` 总返回页对齐地址。

buffer release 事件按 staging slot 跨 step 保存，dirty 为空时记录 compute 最后使用，step-end 也等待这些事件。runner 的 forward 使用独立执行期限；关闭在监督内记录所有 stream 尾事件、drain、解除注册，再执行 `release_views` 清理 hooks、bindings 和 runner 自有 views，覆盖最后一个内部 VMM owner 的析构。调用者额外保留到 `close` 之后的 tensor view 仍有效，其后续使用与最终析构不属于已经结束的 runner 关闭期。NVK device/channel 与首个 UVM 初始化 fd 按进程生命周期保留，backend 成功关闭后可取得同 GPU FIFO 的新独占 lease；不依赖 tinygrad 的退出 finalize 证明 raw CE 已完成。

本轮验证发现并修复了三处生命周期问题：

- cache 重建需要清理 `attn_groups`，否则旧 metadata builder 状态会触发 attention backend 的重复初始化断言。关闭回调现清理该状态，重建恢复 hooks 并使用新的 backend；同进程只复用已 drain 的进程级 FIFO。
- forward/初始化异常的 traceback 可能在 runner bindings 清理后仍持有 staging view。异常关闭现使用 `worker_failed=True`，成功 drain 后继续监督进程退出并保留 FIFO lease，防止延后 CUDA 析构无限阻塞或在故障 worker 内重新初始化。
- native CUDA host 注册原先依赖析构清理，错误无法可靠传到 Python。现提供显式、可报错的关闭协议；drain、注销和 context 清理任一步失败均停止后续释放，保留 owner，不将失败当作可重试的正常关闭。8 项 native 清理协议测试覆盖成功、幂等和各阶段失败。

本地 OPT-1.3B 已完成普通 prefill 和 13 步执行，包含两个并发请求、中途加入的第三个请求及不同结束时刻。三个请求分别生成 12、4、6 个 token。与开启 `VLLM_RUNKV_SYNC_BUFFER_REUSE=1` 的 segment 对照相比，所有 token 和每一步完整 CPU KV backing 的 SHA-256 全部一致。对照必须启用已有复用屏障：未启用的原 segment 运行虽然 token 相同，完整 KV 哈希不一致，不作为逐字节正确性基准。CE 模式始终执行自己的 buffer release 等待，不依赖该环境开关。

固定 replay 分别覆盖 `prefix_blocks=1` 和全 replay 的 `prefix_blocks=0`；默认异步 plan build 和同步 plan build 都已验证。反馈模式记录到 276 个有效样本（46 prefill、230 decode），重建后的新请求再记录 92 个样本，token 与对照一致。反馈计划受运行时序影响，不要求其每一步完整缓存与固定计划逐字节相同。每次真实 CE 重建后均再次运行 4-token 请求；segment 对照只 reset prefix cache 后继续推理，不宣称 segment 也实现了 cache 重建。

实际 worker 需要将扩展安装到当前解释器环境，不能只在仓库根目录生成 `.so`：

```bash
RUNKV_BUILD_TARGET=ce .venv/bin/python setup_runkv.py build_ext --inplace
.venv/bin/python examples/offline_inference/probe_runkv_ce_engine.py \
  --model /data/models/opt-1.3b --tinygrad /tmp/runkv-ce-tinygrad \
  --mode segment --json-output /tmp/runkv-ce-engine-segment.json
.venv/bin/python examples/offline_inference/probe_runkv_ce_engine.py \
  --model /data/models/opt-1.3b --tinygrad /tmp/runkv-ce-tinygrad \
  --mode ce_pipeline --json-output /tmp/runkv-ce-engine-ce.json
# 在上述 segment / ce_pipeline 命令中分别加入以下配置对照：
# --planner static --prefix-blocks 1
# --planner static --prefix-blocks 0
# 默认启用异步 plan build；加 --no-async-plan-build 覆盖同步构建。
.venv/bin/python examples/offline_inference/probe_runkv_ce_engine.py \
  --model /data/models/opt-1.3b --tinygrad /tmp/runkv-ce-tinygrad \
  --mode ce_pipeline --planner feedback --throttle-gbps 2 \
  --json-output /tmp/runkv-ce-engine-feedback-throttle.json
```

### 最终验收记录（2026-10-21）

以下结果均使用本页锁定的 RTX 4090 / 595.91.07 / CUDA 12.8 环境和最终 native 构建。正向探针返回 `passed`；真实 worker 的 gate/done 故障必须同时取得故障信号、实际等待路径、consumer 未越过 wait 和独立 watchdog 终止的证据，才记为 `expected_failure`。关闭异常探针使用各自的 drain/资源保留断言和 watchdog 终止证据。外层探针宿主因总期限杀进程不能算作这些故障验收通过。

真实模型配置为本地 OPT-1.3B、float16、eager、最大长度 256、最多 3 个并发请求、128 MiB CPU KV、64 个 staging blocks、3 个 staging buffers/命令 slots。该布局的 `N_max=128`，每 slot 命令预算 `4 * (9 * 128 + 24)=4704` 字节，页对齐分配 8192 字节。正常批次/forward 期限为 10 秒、关闭期限 5 秒；gate/done 故障仅在目标批改为 0.5 秒，退出宽限 0.5 秒。

| 验证 | 最终结果与证据 |
| --- | --- |
| CE / RunKV 回归集 | `142 passed, 47 subtests passed`，6.88 秒，GPU 可访问，无 skip；包括 CE Python 生命周期、独立 watchdog、故障报告分类、23 项 native 编码/清理协议测试及既有 RunKV offload/async 测试。16 条依赖弃用警告，无测试失败 |
| 真实内存互操作 | 12 项通过；保留 view 在 close 后仍可读写。`cuMemGetAccess` 在最后 view 存活时返回 READWRITE，删除后对原 CUDA base VA 返回 `CUDA_ERROR_INVALID_VALUE`，直接证明 VA 已解除映射 |
| native stream bridge | 连续 8 个 generation 通过 producer 延迟、非法参数发布前拒绝、busy slot 拒绝和 retirement 后复用；queue 仍持有映射时禁止注销，释放 queue/tickets 后显式注销及幂等关闭通过 |
| 独立异步流水 | 11 项通过；3 个 slot 同时在途，12 批循环，每批 6 copy / 312 字节命令 / 1 doorbell；第 13 批 raw retirement 后 consumer 仍在运行，close 等待约 382.92 ms |
| gate 超时 / 外部宿主 | 50 ms gate 期限约 49.87 ms 被观察到，4 项预期失败断言通过且资源保留；真实 CUDA 阻塞调用由外部宿主在约 3.072 秒终止，报告 `timed_out`、入口 124、child -9 |
| 实际 mapper / runner | 23 项通过，包括跨 step dirty-empty、dirty D2H→CPU→H2D、K/V stride、holes、all-skip/空映射、未 flush consumer 的关闭、同进程重建及 pinned allocator 碎片化后的页对齐 |
| 真实固定计划推理 | 普通、static prefix=1、static prefix=0 三组分别与 segment 对照；全部 token 和 13 步完整 KV 哈希一致。同步及默认异步 planner 均通过，重建后的 4-token 输出也一致 |
| 真实反馈 / throttle | 无 throttle 和 2 GB/s throttle 均通过；重建前 276 个反馈样本，重建后 92 个。throttle 实际执行 391 次、累计请求字节 337420288、2 条 auxiliary streams；这些计数不代表实测达到了 2 GB/s |
| 在途 D2H 的真实重建 | 普通、两个 static 配置及 feedback（含 throttle）共 5 次通过；先确认 CE/load 完成，再延迟 compute 并排入实际 dirty D2H，确认 D2H 尚未完成即调用 `initialize_kv_cache`。返回后旧 CPU block 内容正确、事件完成、48 个 hooks 恢复，新请求正常；含重新初始化的总耗时约 327–341 ms |
| 实际反馈等待的 gate/done 故障 | 两项均 `expected_failure`，child -15；prefill 成功后在 decode 注入，实际进入反馈等待，consumer 未越过依赖，独立 watchdog 触发，外部总期限未触发 |
| 实际 step-end 等待的 gate/done 故障 | 两项均 `expected_failure`，child -15；同上，实际命中 step-end 等待。四项批期限均 0.5 秒、关闭宽限 0.5 秒，总进程约 6.9–7.1 秒包含模型加载 |
| 异常 traceback 的关闭 | 9 项通过、`expected_failure`；真实 `execute_model` 异常包装器在 flush/release 尚未发生时关闭，等待约 308.8 ms，原异常保留、bindings 清理、traceback view 内容正确；退出监督和 lease 保留，随后持 GIL 的 native 阻塞由 watchdog SIGTERM（child -15）终止 |
| CUDA 注销异常 | 8 项通过、`expected_failure`；在所有工作 drain 后先外部注销一次 signal，实际 `cuMemHostUnregister` 再次调用返回 `CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED`。错误传到 runner，未执行 raw alias/page 释放，slots、mapping owners 和 runner views 保留；child 忽略 SIGTERM 后由 watchdog SIGKILL（-9）终止 |

done 故障在一次性测试 worker 内将真实 raw release 地址转到备用 signal，同时保持 CUDA/CPU 等待的原 done 不变。报告观察到 `gate=generation`、原 `done=0`、备用 `done=generation` 和 `consumer_marker=0`，验证的是“等待的完成信号永不抵达”，不宣称实际删除了 raw release 指令或诱发了硬件故障。异常 traceback 探针替换 forward body 以精确注入延迟 consumer 和异常；真实模型本身由前述独立 engine 探针覆盖。

最终报告位于本机 `/tmp/runkv-ce-final-interop.json`、`/tmp/runkv-ce-final-async.json`、`/tmp/runkv-ce-mapper-final.json`、`/tmp/runkv-ce-final-pending-*.json`、`/tmp/runkv-ce-final-fault-*.json` 和 `/tmp/runkv-ce-close-{traceback,unregister-error}.json`。`/tmp` 文件不是持久仓库产物；本节保留测试配置和结果，下面命令可重新生成报告。

```bash
.venv/bin/python -m pytest --noconftest \
  tests/v1/kv_offload/test_runkv_ce_*.py \
  csrc/runkv_ce/tests/test_native.py \
  csrc/runkv_ce/tests/test_host_cleanup.py \
  tests/v1/kv_offload/test_runkv_offload.py \
  tests/v1/kv_offload/test_runkv_async.py -q
timeout -k 5s 60s .venv/bin/python csrc/runkv_ce/tests/probe_async_native.py \
  --tinygrad /tmp/runkv-ce-tinygrad
.venv/bin/python examples/offline_inference/probe_runkv_ce_mapper.py \
  --tinygrad /tmp/runkv-ce-tinygrad --json-output /tmp/runkv-ce-mapper.json
for target in feedback step_end; do
  planner=none
  if [ "$target" = feedback ]; then planner=feedback; fi
  for fault in gate done; do
    .venv/bin/python examples/offline_inference/probe_runkv_ce_engine.py \
      --model /data/models/opt-1.3b --tinygrad /tmp/runkv-ce-tinygrad \
      --mode ce_pipeline --planner "$planner" --fault "$fault" \
      --fault-target "$target" --fault-timeout 0.5 --timeout 60 \
      --json-output "/tmp/runkv-ce-fault-${fault}-${target}.json"
  done
done
for case in traceback unregister_error; do
  .venv/bin/python examples/offline_inference/probe_runkv_ce_close.py \
    --tinygrad /tmp/runkv-ce-tinygrad --case "$case" \
    --json-output "/tmp/runkv-ce-close-${case}.json"
done
```

上述 pytest 使用 `--noconftest` 隔离项目级无关 fixtures，并非整个 vLLM 测试套件。没有 GPU 的 sandbox 下同一组原有 CUDA 测试会 skip，不能将其计作 GPU 验证；最终汇总使用可访问 GPU 的执行结果。19 个新增 Python 文件的 Ruff 检查及格式检查通过，`git diff --check` 通过。

首版完成范围限定于上述单 GPU eager 标准布局环境。sleep mode 同时在初始化配置和运行时 sleep/wake 入口拒绝。真实硬件 channel 故障、其他驱动/GPU、多 GPU、CUDA Graph 和长期压力尚未验证；同配置性能对照见下一节，不推广为其他负载的加速结论。容量极限和超长 copy 拆分属于 CPU/编码器测试，未宣称实际执行 65500-copy 或超 4 GiB 的 GPU 批次。最后 view 的检查证明 CUDA VA 解映射，没有直接测量物理显存/FD 总量无泄漏；NVK device/channel 和首个 UVM 初始化 fd 仍按进程生命周期保留。

## 端到端性能定位与修复（2026-10-21）

### 主要瓶颈与实现调整

原实现直接使用 pinned tinygrad 的 `dev.fifos["COPY:0"]`。该 FIFO 和 COMPUTE FIFO 属于 graphics TSG；在 GR channel 上分配的 CE object 会选择 graphics partner CE，即 GRCE。NVIDIA 定义明确说明 GRCE 与 GR 同步，UVM 的普通异步复制选路也会排除 GRCE。CUDA 计算与这个独立 NVK graphics channel 的交替依赖产生了大量毫秒级调度空档，是普通模式约 8.45 倍延迟退化的主要来源。

依据包括 [tinygrad 初始化](/tmp/runkv-ce-tinygrad/tinygrad/runtime/ops_nv.py:589)、[GR channel 的 CE 选路](/home/lyc/inference/cuda_val/open-gpu-kernel-modules/src/nvidia/src/kernel/gpu/fifo/channel_descendant.c:132)、[GRCE 的能力与同步语义](/home/lyc/inference/cuda_val/open-gpu-kernel-modules/src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080ce.h:107) 和 [UVM 排除 GRCE](/home/lyc/inference/cuda_val/open-gpu-kernel-modules/kernel-open/nvidia-uvm/uvm_channel.c:2913)。时间线和仅更换通道后的对照共同支持该结论，未直接采集 GPU context-switch 事件来分解每次切换的时长。

新增 `runkv_ce_channel.py`，查询 `GET_ENGINES_V2` / `CE_GET_CAPS_V2`，排除 GRCE、缺少 SYSMEM 能力或仅用于 decompression 的引擎；优先增强 SYSMEM_READ 能力，同等能力选择较低 ordinal。本机实际选择 `engineType=11`（`NV2080_ENGINE_TYPE_COPY2`，并非物理 CE 编号 11），能力字节 `[226, 3]`，其中 GRCE 位为 0；被排除的 engineType 9/10 为 `[227, 3]`。

TSG、FIFO 和 CE object 必须显式指定同一 engineType；CE object 额外传 `NVB0B5_ALLOCATION_PARAMETERS(version=1, engineType=...)`，不能只填写 TSG/FIFO。该参数的 [VERSION_1 ABI](/home/lyc/inference/cuda_val/open-gpu-kernel-modules/src/common/sdk/nvidia/inc/class/clb0b5sw.h:43) 和 [UVM 分配路径](/home/lyc/inference/cuda_val/open-gpu-kernel-modules/src/nvidia/src/kernel/rmapi/nv_gpu_ops.c:6201) 一致。新 TSG 绑定原 NVK VA space，由 RM 提供隐式同步 context share；这是 COPY 通道的 context-share 类型，不表示退回 GRCE。资源和初始化失败的异常栈由进程级 owner 强引用，backend 关闭仍只释放自身映射、命令和信号。不存在合格引擎或初始化失败时明确报错，不回退旧通道。

gate/done、HOST acquire 的 `SWITCH_TSG`、slot 容量、retirement、buffer release 和关闭协议保持原有约束。另优化 `wait_event`：若已发布的 forward 截止时间早于或等于当前等待期限，复用该监督，避免每次等待前后重复构造 watchdog 状态和查询子进程状态；仍执行 ticket 检查、CUDA event query、超时检查及故障隔离。更短期限或 forward 外的等待仍单独设限。

### 定位证据

在原有 `bench latency` 命令外加 `nsys profile --trace=cuda,osrt --sample=none --cpuctxsw=none`。下表比较更换通道前后的完整 capture，包含初始化、1 次 warmup 和 3 次测量；采集时尚未加入上述 watchdog 状态复用优化。

| 观测 | 原 GRCE 通道 | 独立异步 COPY 通道 |
| --- | ---: | ---: |
| CUDA kernel 数 | 40346 | 40346 |
| CUDA kernel 累计执行时间 | 892.33 ms | 881.23 ms |
| raw gate 提交数 | 3072 | 3072 |
| 合并重叠 kernel 后的 2–4 ms 空档数 | 2511 | 9 |
| 上述空档累计时长 | 5326.08 ms | 29.05 ms |
| 3072 次 event create + destroy 的 CPU API 总时长 | 1.13 ms | 0.77 ms |

因此逐批 event 创建/销毁不是原来秒级差距的主因。raw CE 命令不出现在 CUPTI kernel 表，kernel 间空档不能等同于 GPU 完全空闲；profiling 本身也影响计时，正式延迟只采用下述未开启 profiler 的运行。

反馈模式两后端各有 40376 次 kernel，106 种 kernel 名称与 grid 签名的计数完全一致，计算工作量接近；CE 仍有 3072 次 raw gate 提交。按共同生成窗口和主线程过滤，CE 的休眠合计约 15.07 ms，条件等待比 segment 多约 9.65 ms，均不足单独解释全部剩余差距。因此不将反馈差距全部归因于 `sleep(0.0001)`、GIL 或 event 分配，也不宣称已经消除了反馈路径的所有 CPU 开销。

### 相同脚本和配置复测

全程使用现有 `vllm/benchmarks/latency.py`，入口 `python -m vllm.entrypoints.cli.main bench latency`，未改测试脚本。原始 `.command.json` 逐条重放，仅替换 `--output-json` 路径，并程序核验其余参数和环境覆盖完全一致。

- RTX 4090、595.91.07、CUDA 12.8、PyTorch 2.11.0+cu128；模型 `/data/models/opt-1.3b`，float16、seed 0、eager，关闭 cascade attention。
- batch=4、input=128 token IDs、output=32 tokens；最大模型长度/批 token 数 512、最大并发 4、GPU memory utilization=0.5。
- 3 个 device buffers、128 staging blocks、1 GiB CPU KV；无 prefix cache。`VLLM_ENABLE_V1_MULTIPROCESSING=0`、`VLLM_RUNKV_SYNC_BUFFER_REUSE=1`、`VLLM_NVTX_SCOPES_FOR_PROFILING=0`。
- 每模式 3 个独立进程，每进程 warmup 1 次、计时 3 次，汇总 9 个样本的中位数。两后端顺序按轮次交替，第二轮先 CE，其余先 segment。
- feedback 组额外启用 `prev_layer_output_dynamic`、`io_prefix_blocks=1`、`planner=feedback`，保留默认异步 plan build；其余配置不变。

| 模式 | 修复前 CE | 修复后 CE | 本轮 segment | 修复后 CE / segment | CE 相对原实现 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 普通 baseline | 1689.66 ms | 199.24 ms | 199.17 ms | 1.0004×，基本持平 | 延迟降低 88.21%，约 8.48× 加速 |
| feedback | 480.96 ms | 472.70 ms | 428.96 ms | 1.1020×，仍慢 10.20% | 延迟降低 1.72% |

修复前 segment 中位数分别为 199.94 ms、422.68 ms。本轮普通模式各进程中位数范围为 segment 185.69–199.41 ms、CE 197.76–201.01 ms；feedback 为 segment 427.55–429.98 ms、CE 471.36–474.08 ms。普通模式的 0.04% 汇总差异远小于进程间波动，不能解释为稳定领先或落后。单独更换通道的中间轮次为普通模式 CE 200.87 ms / segment 198.98 ms，feedback CE 474.89 ms / segment 426.53 ms；小幅 watchdog 优化的独立收益未被这些样本严格分离。

由每批固定 128 个输出 token 换算，本轮普通模式吞吐 CE 642.43、segment 642.66 token/s；feedback 为 CE 270.78、segment 298.40 token/s。计时包含 scheduling、prefill、decode、detokenization，不包含模型加载和 warmup；输入为 token IDs，不包含文本 tokenization。它不是原始 DMA 带宽或 TTFT 测量。反馈策略受运行时序影响，也不是隔离 CE 提交成本的实验；剩余约 10% 差距尚未完整归因。

### 修复后的正确性与故障回归

使用最终代码重新运行 CE/RunKV 回归：**158 passed、56 subtests passed，7.01 秒，GPU 可访问、无 skip**；16 条依赖弃用警告。新增测试覆盖引擎能力筛选、三层 engineType 和 VERSION_1 参数、失败初始化资源保留、backend 必须使用独立 FIFO，以及更早 forward 期限的复用和错误传播。5 个本轮变更 Python 文件的 Ruff 检查/格式检查与 `git diff --check` 通过。

真实互操作 12 项、异步流水 11 项、mapper 23 项、gate timeout 4 项均通过。普通、static prefix=1、static prefix=0 的 token、13 步完整 CPU KV 哈希及重建后的输出均与此前保存的 segment 正确性对照一致。普通、两个 static 和两个 feedback 配置均在旧 cache 实际 D2H 尚未完成时重建成功，总重建耗时约 330–341 ms。feedback 重建前后分别得到 276/92 个有效样本；2 GB/s throttle 路径实际执行 390 次、请求 330825728 字节、使用两条辅助 stream。

真实反馈/step-end 的 gate/done 四种故障全部 `expected_failure`，期限与宽限均 0.5 秒，实际等待路径命中、consumer 未越过 wait、独立 watchdog SIGTERM 终止（child -15），未依赖外层总超时。异常 traceback 关闭 9 项通过，等待约 312.05 ms 后保留退出监督；真实注销错误 8 项通过，保留资源并由 watchdog SIGKILL 终止（child -9）。这些故障注入边界与上一节相同；此次性能修改没有放宽超时或关闭契约。

最终结果和证据已归档到 [结果汇总](/home/lyc/inference/vllm-RunKV/exp_results/runkv_ce_e2e_20261021_optimized/summary.json)，同目录保存 12 组原始 JSON、命令和日志；`regression/` 保存回归及固定计划对照报告，`profiles/` 保存 Nsight capture、SQLite 和带统计口径的汇总。修复前结果保存在 `exp_results/runkv_ce_e2e_20261021_existing/`；仅更换通道的中间结果保存在 `exp_results/runkv_ce_e2e_20261021_fixed/`。端到端性能脚本本身不保存 token，正确性结论来自单独运行的既有 engine 探针。

## 按仓库配置的 OPT-6.7B 对照（2026-10-21）

此前 OPT-1.3B 的 `bench latency` 是通道性能定位实验，不代表本节的仓库配置测试。按用户指定，使用 `/data/models/opt-6.7b-8k`，直接调用现有 batch/pipeline 与 `opt_replay_component_mfu.py`，比较 RunKV `segment` 和 `ce_pipeline`。

| 原始配置 | GPU utilization | CPU 预算 | 四组实际 B / P / D | replay allocation |
| --- | ---: | ---: | --- | --- |
| `configs/benchmark_batch_opt_6.7b.json` | 0.9 | 47.9 GiB | 32/1000/64、32/2000/32、32/4000/32、16/8000/32 | concentrate |
| `configs/staged_resource_benchmark_opt_6.7b_io.json` | 0.7 | 47.9 GiB | 32/1000/128、32/2000/64、32/4000/32、16/8000/32 | spread（入口默认） |
| `configs/staged_resource_benchmark_opt_6.7b_sm.json` | 0.7 | 67.9 GiB | 32/1000/128、32/2000/64、32/4000/32、16/8000/32 | spread（入口默认） |

P 是现有脚本的 prompt words，不是预生成 token IDs。使用字段实际值：部分 `name` 中的 batch、prompt、decode 标记与字段不一致。三组均保留 prefix_blocks=10000000、3 个 device buffers、GPU fraction=0.9、feedback planner、异步 plan build、eager 和原有 profiling。原始配置不修改；派生文件逐 case 拆分并交替两后端顺序，除 H2D 模式、结果目录以及跳过无关 TightLLM 的控制项外，输入参数保持不变。

IO 保留 process 干扰 `0:24,16:12,32:8`、H2D、256 MiB buffer、max 24 GB/s；SM 保留 process 干扰 `0:0,16:50,32:33.3`、4096 阶 float16 矩阵。阶段按 step 切换，实际启动的竞争进程数预期为 0→1→2。日志中的 nominal/actual_target 是控制器按进程份额换算的名义值，不作为实测 PCIe 带宽或 SM 利用率。

常规 pipeline 使用已有 `--skip-tightllm --skip-sqlite --skip-analysis`，保留采集，结束后导出 SQLite；干扰 pipeline 使用已有 `skip_tightllm=true`，其导出和分析保持配置原值。新增 batch/CLI 对 `ce_pipeline` 的识别与 H2D 参数透传，默认仍为 segment；入口回归 **36 passed**。

首次常规 CE 启动暴露大缓存注册缺陷：第 18 层、单层 1071382528 字节、前 17 层已注册 18213502976 字节时，tinygrad 通用分配器的 `NV_ESC_RM_MAP_MEMORY_DMA` 返回 `NV_ERR_NO_MEMORY`。该调用额外映射到 `dev.virtmem` 对应的 RM 默认地址空间，而 COPY 通道使用 `dev.vaspace` 的 UVM 地址空间。修复为保留 OS descriptor、UVM external range 与实际通道映射，移除 CPU cache 的冗余 RM DMA 映射；不修改 pinned tinygrad，也不缩减配置缓存。部分失败仍保留源 owner 并隔离 backend，错误增加地址、大小和已注册总量。原有互操作探针 **12 项通过**，原配置随后成功注册 32 层、分配 15.96 GiB HS 并完成首项推理。具体 RM 内部额度未单独测量，不将其解释为物理显存不足。 新增 7 项 CPU 资源回归覆盖 descriptor/UVM 映射、共享 owner 复用、释放顺序和各阶段失败保活；与 channel 测试合计 27 passed、6 subtests passed。错误附注兼容 Python 3.10，不因缺少 `BaseException.add_note` 掩盖原异常。驱动依据是 [默认 VA space 约定](/home/lyc/inference/cuda_val/open-gpu-kernel-modules/src/common/sdk/nvidia/inc/class/cl0070.h:51) 和 [UVM 外部分配映射](/home/lyc/inference/cuda_val/open-gpu-kernel-modules/kernel-open/nvidia-uvm/uvm_map_external.c:903)：后者直接从 RM memory handle 导入物理分配并构造实际通道页表，不依赖默认 VA space 已有 DMA mapping。

本轮还修正了已有离线分析口径：staged analyzer 按 manifest 中最终 `passthrough_args` 解析有效干扰配置，兼容实际 controller 的 `target`、`step_start_s/end_s` 字段，恢复正确的 S1/S2/S3 和阶段耗时；decode 吞吐的分子改为实际计时 decode-only steps 的 scheduled tokens，总输出预算只作参考。缺失 NVTX 或无效 token 计数的步骤同时从分子、分母排除，支持 `decode` / `decode_only`，合并 nested/flat 的缺失步骤并去重。新增 31 项分析回归通过，连同相关既有测试共 50 passed。原始 manifest、trace 和 JSONL 不修改；修正后的 8 份 IO 离线报告已单独保存在 `reanalysis/`，原 pipeline 分析产物视为修正前存档。

测试进度：按用户最新要求，常规和 IO 共 **16/16 次成功、8/8 组对照完成** 后暂停；SM 的 8 次标记为 `deferred_by_user`，本轮未执行。GPU 已无测试负载（0% utilization）。每份配置/后端仅运行原定的一批请求，未额外增加 warmup/repeats。主要指标已从完整 NVTX `inference_loop` 提取，以 B×D 除以时长；排除模型加载和 add_requests/tokenization，包含 prefill、decode、调度、干扰阶段切换及 profiling。decode 子集沿用既有分析工具，以实际 scheduled_tokens 计数。原始命令、配置 SHA-256、派生配置、成功/失败尝试和日志保存在 `exp_results/runkv_ce_opt67_configs_20261021/`；最终结果以该目录汇总为准。

### 常规与 IO 最终结果

以下为完整 NVTX `inference_loop` 耗时，正的 CE 变化表示更慢。只比较同一原始配置内的后端；普通与 IO 的工作量、GPU 预算和 replay allocation 不同，不用跨场景差值量化干扰收益。

| 场景 | B / P / D | segment（s） | CE（s） | segment / CE（输出 token/s） | CE 耗时变化 |
| --- | --- | ---: | ---: | ---: | ---: |
| 常规 | 32 / 1000 / 64 | 42.183 | 42.066 | 48.55 / 48.69 | -0.28% |
| 常规 | 32 / 2000 / 32 | 43.323 | 43.320 | 23.64 / 23.64 | -0.01% |
| 常规 | 32 / 4000 / 32 | 85.874 | 86.431 | 11.92 / 11.85 | +0.65% |
| 常规 | 16 / 8000 / 32 | 88.935 | 90.456 | 5.76 / 5.66 | +1.71% |
| IO | 32 / 1000 / 128 | 175.698 | 176.228 | 23.31 / 23.24 | +0.30% |
| IO | 32 / 2000 / 64 | 170.185 | 175.621 | 12.03 / 11.66 | +3.19% |
| IO | 32 / 4000 / 32 | 176.823 | 179.074 | 5.79 / 5.72 | +1.27% |
| IO | 16 / 8000 / 32 | 186.723 | 189.396 | 2.74 / 2.70 | +1.43% |

本轮常规 CE 耗时相对 segment 为 −0.28% 至 +1.71%，IO 为 +0.30% 至 +3.19%，没有观察到此前的数量级退化。每配置仅一批带 profiling 的运行，几个百分点的差异不能当作稳定性能结论。脚本总耗时另含初始化和 Nsight 报告处理；例如 IO 第一项脚本总耗时约为 segment 217.05 s、CE 278.62 s，而实际推理为 175.698 s / 176.228 s，不能将前者的差距当作推理退化。

16 次最终运行均通过原始配置 SHA-256、派生参数及有效 manifest 参数核对；8 次 IO 均确认 0→1→2 个竞争 worker 和三个目标阶段。初始两次 CE 大缓存注册失败仍保留在 `run_status.json` 的 attempts 与日志中，不参与性能比较。原始 CE 数据复制不完整呈现在 CUPTI MEMCPY 表中，现有 DMA 表不作为两后端真实 KV 流量的对照依据。

本轮最终 CPU 联合回归 **95 passed、6 subtests passed（0.55 s）**，覆盖入口透传、host 映射资源及修正的分析工具；真实互操作探针 12 项通过。8 份 IO staged/per-layer 离线报告重建成功，原始 trace/manifest/JSONL 未改。本轮 GPU 验证范围为上述互操作和 16 次配置运行；原生与故障注入的历史回归见上一节。

结果见 [配置测试报告](/home/lyc/inference/vllm-RunKV/exp_results/runkv_ce_opt67_configs_20261021/report.md)、[完整指标与审计](/home/lyc/inference/vllm-RunKV/exp_results/runkv_ce_opt67_configs_20261021/summary.json)、[重分析说明](/home/lyc/inference/vllm-RunKV/exp_results/runkv_ce_opt67_configs_20261021/reanalysis/README.md)。实际命令、派生配置、日志、失败尝试和离线编排均在同一实验目录；SM 保留待后续明确继续。

## 代码改动清单

下列路径包含已实现组件与第三阶段接入改动；完成范围以各阶段验证记录为准。

| 文件 | 改动 |
| --- | --- |
| `vllm/v1/worker/runkv_ce_pipeline.py` | 新增 Python 组件，封装固定版本 NVK 初始化、共享内存注册、有界等待及 allocation owner 生命周期 |
| `scripts/run*_benchmark_batch.py`、`scripts/run*_benchmark_pipeline.py` 及 staged 入口 | 允许 JSON/CLI 选择 CE，并独立透传两系统 H2D 模式；原始配置不修改 |
| `tools/analyze_staged_resource_comparison.py`、`tools/analyze_per_layer_timing.py` | 修正有效干扰阶段、实际字段兼容，以及同一计时窗口内的 decode token 分子 |
| `vllm/v1/worker/runkv_ce_channel.py` | 枚举并选择非 GRCE 的异步 COPY engine，显式创建 TSG/FIFO/CE object，缓存通道和初始化失败资源至进程退出 |
| `vllm/v1/worker/runkv_ce_watchdog.py` | 独立进程监督初始化、在途批次、host 等待和关闭；超时先 SIGTERM，宽限届满 SIGKILL |
| `csrc/runkv_ce/` | 新增编码、整批校验与容量检查、提交、固定 slot 池、CUDA stream bridge 和 bindings；复用 prototype 的已测代码 |
| [setup_runkv.py](/home/lyc/inference/vllm-RunKV/setup_runkv.py) | 构建独立 `runkv_ce` 扩展，沿用现有 `runkv_kernels` 的 UVA D2H |
| [gpu_model_runner.py](/home/lyc/inference/vllm-RunKV/vllm/v1/worker/gpu_model_runner.py) | staging allocation、组件持有、mapper 分支、buffer release、有界反馈/step-end 等待，以及含异常路径的重建和关闭入口 |
| [gpu_worker.py](/home/lyc/inference/vllm-RunKV/vllm/v1/worker/gpu_worker.py) 及实际 worker 的宿主执行入口 | shutdown 调用 runner 关闭入口；宿主独立监督执行期限、接收故障并终止无响应 worker |
| [kv_cache_offload_config.py](/home/lyc/inference/vllm-RunKV/vllm/v1/core/kv_cache_offload_config.py)、[arg_utils.py](/home/lyc/inference/vllm-RunKV/vllm/engine/arg_utils.py) 及实验入口 | 增加 `ce_pipeline`、等待期限与关闭宽限配置和首版范围检查，拒绝 sleep mode |
| `examples/offline_inference/probe_runkv_ce_interop.py` | 第一阶段独立互操作入口，可重复定位共享内存问题 |
| `examples/offline_inference/probe_runkv_ce_async.py` | 第二阶段异步排序、slot 池、延迟 consumer 关闭、gate deadline 和宿主强制超时探针 |
| `examples/offline_inference/probe_runkv_ce_mapper.py` | 实际 mapper 的 buffer 复用、空批、跨 step D2H/H2D、runner 关闭与重建探针 |
| `examples/offline_inference/probe_runkv_ce_engine.py`、`runkv_ce_engine_faults.py` | 真实 OPT 固定/反馈计划、KV/输出对照、throttle、在途 D2H 重建，以及反馈/step-end 的 gate/done 故障探针 |
| `examples/offline_inference/probe_runkv_ce_close.py` | 异常 traceback 延后析构和真实 CUDA 注销错误的退出/资源保留验证 |
| `tests/v1/kv_offload/test_runkv_ce_*.py` | 范围校验、ticket retirement、执行期限/进程监督、资源保留、runner 接入及故障报告证据分类测试 |
| `csrc/runkv_ce/tests/` | native 编码、ring/notifier、发布前拒绝、CUDA host 清理协议；独立 native stream bridge 实机探针 |

## 验收和机制记录

| 验收项 | 必须观察到的行为 |
| --- | --- |
| 数据正确 | source gaps、destination holes、K/V outer slices 和 skip 语义正确 |
| 执行有序 | 延迟 producer 或 D2H 时，consumer 和 buffer overwrite 不提前执行 |
| 异步提交 | 提交函数无逐批完成轮询，计算可继续排队 |
| 资源复用 | slot 池反复回绕、连续 decode 和显式关闭无提前复用或释放 |
| 容量边界 | 最坏碎片数符合预分配预算；超限/非法范围在排入依赖和发布前拒绝；长度拆分无截断或越界 |
| 故障有界 | gate 不放行或 done 不写入时，真实 worker 在配置期限及关闭宽限内报错退出；不提前解映射或重发 |
| 关闭契约 | raw 完成但 consumer/D2H 未完成时，关闭/重建仍等待 CUDA 最后使用；异常缺失 release event、存活 views 均不导致提前释放 |
| 首版范围 | sleep mode 在 CE 资源创建前明确拒绝，运行时不进入 sleep/wake |
| 应用运行 | 原有逐层预取、replay、反馈 events 和 step 结束回写完整工作 |
| 机制可追溯 | 解码实际提交命令，核对数据命令数、流水模式、批末 flush/完成和队列发布次数 |

保存 GPU/驱动、tinygrad commit、后端配置、slot 数及命令容量预算、等待期限与关闭宽限，以及上述正确性和故障注入结果。性能记录 CPU 准备/提交、layer-ready、吞吐和延迟即可；不以明显优于 segment DMA 作为交付条件。保留现有 segment 模式作为回归和消融入口。

## 参考实现

- [动态 H2D 批量命令提交与 CE 流水设计及代码测试索引](/home/lyc/inference/cuda_val/h2d_ce_pipeline_design_index.md)
- [C++ prototype](/home/lyc/inference/cuda_val/h2d_raw_ce_probe.cpp) 和 [Python 初始化与测试驱动](/home/lyc/inference/cuda_val/h2d_raw_ce_probe.py)
- [固定版本 tinygrad NVK 分配和映射](https://github.com/tinygrad/tinygrad/blob/794d314db5f67328b86886898e30f3c6a6d21a39/tinygrad/runtime/ops_nv.py#L445-L511)
- [UVM HOST acquire 编码](/home/lyc/inference/cuda_val/open-gpu-kernel-modules/kernel-open/nvidia-uvm/uvm_turing_host.c:108) 和 [RM FD 导入定义](/home/lyc/inference/cuda_val/open-gpu-kernel-modules/src/common/sdk/nvidia/inc/ctrl/ctrl0000/ctrl0000unix.h:364)
- [CUDA 12.8 VMM](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-driver-api/group__CUDA__VA.html) 和 [stream memory operations](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-driver-api/group__CUDA__MEMOP.html)
- [RunKV segment DMA 验证方案](/home/lyc/inference/vllm-RunKV/docs/design/runkv_segment_dma_validation.md)

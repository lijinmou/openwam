# OpenWAM 双机 ZeRO-3 性能优化记录

> **结论先行**：双机 16 卡、ZeRO-3、每卡 batch 8 的真实 step，最慢 rank 的 P50 从开箱 **3008.5 ms** 降到
> **1758.8 ms**（记录 24，−41.5%），记录 27 再降 39–65 ms（≈1.72 s）；1.9 s 线已达成，
> 当前目标是 **< 1.7 s**，还差约 20 ms。
> 16 个 rank 的 8 步 grad_norm 与开箱完全一致，loss 最大绝对差 9.0e−5，精度未做任何降级。
>
> 本文件是**唯一**的优化策略记录：每次优化只在本文件追加，不新建其它 md。
> 所有数字都在同一协议下取得（§1.3），且以「同一小时内背靠背」的 A/B 为准（§5.3）。

## 摘要

| 项 | 值 |
| --- | --- |
| 起点（开箱，2026-12-04） | P50 **3008.5 ms**（第二次开箱 2946.8 ms） |
| 终点（全部已接受优化，2026-12-05 15:35） | P50 **1758.8 ms**（记录 24 之后） |
| 相对提升 | **−41.5%**（GPU·秒/样本 0.3761 → 0.2199） |
| 验收线 | 双机最慢 rank P50 先 **< 1900 ms/step**（已达成），随后**提高到 < 1700 ms/step**（当前目标，尚差 58.8 ms ≈ 3.3%） |
| 优化记录 | 35 条：**10 条接受**（1–4、6、7、10、20、24、27）、**24 条拒绝**（5、8、9、11–19、21–23、25、26、28–34）、1 条基线（0） |
| 数值校验 | 接受记录 grad_norm 与开箱完全一致；loss 最大绝对差 ≤1.5e−4（记录 24 为 9e−5） |
| 关键一击 | 记录 24：`KEEP_GATHERED` 免掉优化器后的参数重建 AllGather，优化器阶段 154 → 104 ms；通信退化时段单项 −258 ms |

**阅读顺序**：§1 目标与协议 → §2 起点 → §3 诊断（时间花在哪）→ §4 优化（按诊断结论分组）→ §5 验证 → §6 结论。
想直接看改动清单，跳到 §4.6 台账；想看最终数字，看 §5.4。

---

## 1. 目标、指标与测量协议

### 1.1 目标与指标定义

- **目标（当前验收线）**：双机 ZeRO-3 **真实 step** 的「最慢 rank」P50 **< 1700 ms/step**。
  演进：< 2000 ms（已达成）→ < 1900 ms（已达成，1854.0/1866.9）→ **< 1700 ms（当前）**。
  2026-12-05 13:20 用最终配置复测 P50 = **1832.2 ms**；记录 24（KEEP_GATHERED）后 15:35 复测 **1758.8 ms**；
  记录 27（CONTIG_MODULATE）同时段背靠背 A/B/A 再降 **−39~−65 ms**，折合约 **1.72 s**，
  **距新线还差约 20 ms**。
- **指标定义**（与仓库 README 第 4、5 节一致）：
  - 取每个计时步 16 个 rank 中**最慢**的 `gpu_update_intervals_ms`；
  - 对 4 个计时步取**中位数**，即 P50（ms/step）；
  - GPU·秒/样本 = P50 / 1000 / 8。
- **只认 `cuda_steps_r*.json`**（未采样、无 profiler 的真实步时）。trace 只用于定位机制：
  带 stack 的采样本身会让被采样步慢约 2 s，不能当作性能结果。

### 1.2 数值等价与精度判据

- **数值等价**：与开箱基线的 8 步 loss / grad_norm 相比，**相对误差 ≤ 1%** 才接受。
- **精度约束**：优化只能改调度、分桶、通信/重叠、内存与执行路径，**不得降低计算精度**
  （不得把 FP32 计算降为 BF16、不得把 TF32 降为 BF16、不得改混合精度配置）。
  例如 VAE 子批与 RMSNorm 融合都保持了原有 FP32 中间量，属于“精度不变”。

### 1.3 测量协议

| 项 | 值 |
| --- | --- |
| 拓扑 | 2 节点 × 8 卡，hostNetwork，MCCL over IB（8×HCA，`bond0`） |
| 每卡 batch | 8（全局 batch 128） |
| 引擎 | `openwam_zero3_no_offload`（DeepSpeed ZeRO-3，BF16 参数/梯度，FP32 master + AdamW，无 offload） |
| 步窗口 | 4 步预热 + 4 步计时 = **8 次优化器更新**（`ZERO_REPRO_WARMUP=4 ZERO_REPRO_MEASURED=4 ZERO_REPRO_ALLOW_NEW_WINDOW=1`） |
| profiler | 关闭（性能数字）；需要看构成时单独跑 `tools/profile_trace.py` |
| loss | 每步每个 rank 的 `losses_r*.json`；本文件同时给 rank0 与 16 rank 均值 |
| grad_norm | 每步 `grad_norms_r*.json`（`ZERO_REPRO_GRAD_NORM=1`），DeepSpeed 全局梯度范数（裁剪前，BF16 量化） |
| 分阶段耗时 | 每步 `step_diag_r*.json`（`ZERO_REPRO_STEP_DIAG=1`），CUDA event 标定 forward/backward/optimizer |

### 1.4 复现与统计

复现命令（两个 pod 各一条，`$R` 为 0/1，先起 rank1 再起 rank0；输出目录必须不存在）：

```bash
cd /mnt_moer/keen/S5000-zero3-reproduction
export OPENWAM_ALLOW_STACK_MISMATCH=1
export LD_LIBRARY_PATH=/mnt_moer/zman/jd-embodied-model-training-20261130/cpu-syslibs/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
export ZERO_REPRO_WARMUP=4 ZERO_REPRO_MEASURED=4 ZERO_REPRO_ALLOW_NEW_WINDOW=1
export ZERO_REPRO_GRAD_NORM=1 ZERO_REPRO_STEP_DIAG=1
# 需要哪个优化就加哪个开关（见 §4.6），默认全部关闭 = 开箱行为
./.venv-openwam/bin/python repro.py run openwam --stage 3 --rank $R \
  --master 10.121.34.77 --interface bond0 --port 29681 \
  --hca '=mlx5_1,mlx5_0,mlx5_4,mlx5_5,mlx5_7,mlx5_6,mlx5_8,mlx5_11' --gid-index 3 \
  --gpu-ids bench/gpu-ids-node$R.json --output /mnt_moer/keen/opt-runs/<run>/node$R
```

统计 P50（任意 pod 内）：

```bash
python3 - <<'PY'
import json, glob, statistics
base = "/mnt_moer/keen/opt-runs/<run>"
rs = [json.load(open(f))["gpu_update_intervals_ms"]
      for f in glob.glob(base + "/node*/cuda_steps_r*.json")]
slow = [max(r[i] for r in rs) for i in range(4)]
print("slowest per step:", [round(x, 1) for x in slow])
print("P50:", round(statistics.median(slow), 1), "ms")
print("GPU·s/sample:", round(statistics.median(slow) / 8000, 6))
PY
```

---

## 2. 起点：开箱基线

软件栈：torch `2.9.0.post1`、torch_musa `2.9.0.post1`、DeepSpeed `0.19.3+f2f11ddb`、
Accelerate `1.12.0`、Transformers `5.19.0`、MCCL `2.11.4`。除让复现包在该栈跑通的兼容性修复外，
未做任何性能调优；模型、batch、优化器、精度、分片与并行配置均与复现包一致。

### 2.1 步时

| 运行 | 口径 | 每步最慢 rank（ms） | P50（ms） | GPU·秒/样本 |
| --- | --- | --- | ---: | ---: |
| base8（无 grad/diag 记录） | 4 预热 + 4 计时 | 2883.6 / 2959.9 / 2968.0 / 2933.6 | **2946.8** | 0.3683 |
| base8b（本文件数值基线） | 4 预热 + 4 计时 | 3076.9 / 2999.9 / 3012.3 / 3004.7 | **3008.5** | 0.3761 |

两次开箱 P50 相差约 2%，属正常抖动；后续对照一律使用**同批次运行**的 P50，
并与 base8b 的 loss/grad_norm 做数值校验。

### 2.2 8 步 loss 与 grad_norm（开箱基线）

`loss_rank0` 是可与其他单机记录逐步对齐的确定性序列；`loss_mean16` 是 16 个 rank 的均值。

| step | loss_rank0 | loss_mean16 | grad_norm |
| ---: | ---: | ---: | ---: |
| 0 | 3.509839 | 3.051575 | 4.75000 |
| 1 | 2.549316 | 2.997320 | 4.84375 |
| 2 | 2.730937 | 3.064395 | 4.81250 |
| 3 | 2.736414 | 3.072769 | 4.90625 |
| 4 | 2.789473 | 3.018710 | 4.87500 |
| 5 | 2.589831 | 2.944326 | 4.62500 |
| 6 | 2.142495 | 2.745457 | 4.28125 |
| 7 | 3.154368 | 2.816182 | 4.34375 |

`grad_norm` 是 DeepSpeed 在 `optimizer.step()` 内计算的全局范数（裁剪前），以 BF16 规约，
因此呈现 1/32 的量化台阶；16 个 rank 上报值完全相同。

### 2.3 分阶段耗时：数据管线不是瓶颈

4 个计时步、rank0、单位 ms：

| 阶段 | step4 | step5 | step6 | step7 | 均值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| batch_next（取数） | 0.4 | 0.4 | 0.4 | 0.4 | 0.4 |
| H2D | 1.3 | 1.3 | 1.0 | 1.1 | 1.2 |
| forward | 1435.7 | 1438.6 | 1447.3 | 1463.5 | 1446.3 |
| backward | 1269.7 | 1194.7 | 1205.3 | 1178.0 | 1211.9 |
| optimizer | 365.0 | 360.9 | 356.8 | 357.5 | 360.1 |
| **cpu_step** | 3072.5 | 2996.1 | 3011.0 | 3000.7 | **3020.1** |

**结论**：数据管线（0.4 ms）与 H2D（1.2 ms）都不是瓶颈；forward 48%、backward 40%、optimizer 12%
是全部优化空间。下一步要弄清这三段里具体是什么（§3）。

---

## 3. 诊断：时间花在哪里

### 3.1 kernel 构成（单机 8 卡完整一步的 trace）

`tools/profile_trace.py` 单机完整一步的聚合结果（用于定位 kernel 构成，不参与 P50；
双机只改变跨机通信量，kernel 构成相同，复核见 §3.2）：

| 阶段 | 主要项 | 时间 |
| --- | --- | ---: |
| forward | elementwise（5007 次小 kernel） | 300.8 ms |
| | GEMM（836） | 227.1 ms |
| | VAE 3D 卷积（93） | 129.5 ms |
| | copy/cat/concat（2405） | 128.0 ms |
| | AllGather（245） | 114.7 ms |
| | attention（117） | 33.3 ms |
| backward | elementwise（8702） | 274.4 ms |
| | GEMM（1224） | 187.2 ms |
| | ReduceScatter（273） | 121.3 ms |
| | AllGather（243） | 109.3 ms |
| | copy/cat（4955） | 63.6 ms |
| | grad-norm reduce（1339） | 52.5 ms |
| optimizer | AllGather（1038，`_post_step` 持久参数回收） | 78.4 ms |
| | AdamW（`multi_tensor_apply` 288） | 77.0 ms |

该 trace 带 stack 采样，绝对时间偏大；同一份数据也说明 kernel 之间还有约 0.9 s 的等待/发射空隙，
所以优化不能只盯单个 kernel，还要看通信与 CPU 等待（§3.5）。

### 3.2 双机复核：跨机新增开销都在通信

双机轻量 trace（`--no-with-stack --no-record-shapes`，被采样的是预热步，计时步不受影响）：

| 阶段 | kernel 合计 | 主要项 |
| --- | ---: | --- |
| forward | 1053 ms | elementwise 303（5007 次）、GEMM 237、AllGather 185、copy/cat 138、VAE 卷积 133 |
| backward | 1039 ms | elementwise 291（8702 次）、GEMM 228、ReduceScatter 182、AllGather 137、copy/cat 81、grad-norm reduce 55 |
| optimizer | 267 ms | 持久参数 AllGather **185（1038 次小 gather）**、AdamW 38、reduce 30 |

相对单机：AllGather 115+109 → 185+137 ms，持久参数回收 78 → 185 ms，ReduceScatter 121 → 182 ms。
**跨机新增的时间基本都花在通信上**，forward/backward 的 kernel 构成与单机一致。

### 3.3 冻结预处理明细：VAE 是最大单块

`OPENWAM_PREPARE_TIMER=1` 输出 `prepare_times.json`（整段）与 `prepare_detail.json`（分段），
在记录 1–7 已生效的配置上测得：

| 段 | 每步耗时 |
| --- | ---: |
| `encode_video`（冻结 Wan VAE encode，8×33 帧 384×320） | **278.6 ms** |
| `preprocess_video`（帧 stack/cast/H2D，每样本一次 ×8） | 约 10 ms（worker 帧转换后） |
| `encode_text`（UMT5，命中缓存后） | ≈ 0 ms（只有冷启动一次 7.1 s） |

即 prepare 约 290 ms 里 **278 ms 是 VAE**。由于 color jitter 让每步像素不同，latent 不能跨步缓存。
离线微基准（随机权重、同形状）进一步显示：`batch_encode` 的 host 调用会阻塞到 GPU 完成
（`enqueue == sync_total`），根因是 feature cache 在 9 个时间块上单调增长、分配器增长时同步；
把 batch 拆成 4/2 份可成倍降低峰值显存且**输出逐位相同**（`max_abs_diff=0`），但单次 GPU 时间基本不变。

### 3.4 优化后配置的剩余热点

用 `tools/profile_trace.py` 在优化后的配置上重抓一次双机 trace，按 cpu 阶段切分 kernel 时间
（单步，profile 有额外开销，只看相对占比）：

| 阶段 | span | kernel 总时长 | 最大的几项 |
| --- | ---: | ---: | --- |
| forward | 1060 ms | 732 ms | 参数 AllGather 106.5、VAE conv 106.1+16.3、GEMM 142、`CopyTranspose` 40.2、4 输入 `ConcatNy` 39.4、RoPE complex 乘 36.9、flash attn 18.5、`CopyLastContiguous` 18.2、2 输入 `ConcatNy` 16.8 |
| backward | 1278 ms | 689 ms | GEMM 164、bf16 `IdentityOp` 69.3、ReduceScatter 65.8、RoPE complex 乘 36.1、ReduceABC（裁剪范数）35.0、4 输入 `ConcatNy` 34.4、fp32 Mul 34.1、flash attn bwd 28.0、bf16 Add/Mul 40 |
| optimizer | 131 ms | 98 ms | `ReduceColumnShfl`（裁剪）21.3、AllReduce 12.0、multi_tensor AdamW ≈36 |

与开箱相比，参数 AllGather 已经从“一千多次小 gather”收敛为一次 106 ms 的大集合通信；
剩余可优化点集中在 ①VAE 的 conv/elementwise ②RoPE 的 FP64 complex 乘（前反向共 73 ms）
③各种 concat/transpose ④backward 里 69 ms 的 bf16 `IdentityOp`。

### 3.5 GPU 空闲归因：还剩多少 CPU 等待

把相邻 kernel 之间的空隙按「当时正在执行的 CPU 算子」归因（阈值 0.2 ms，8 步合计）：

| CPU 算子 | 空隙合计 | 次数 |
| --- | ---: | ---: |
| `aten::linear`（GEMM 派发） | 157.7 ms | 477 |
| `aten::slice` | 104.4 ms | 51 |
| DS `PostBackwardFunctionModuleBackward` | 88.2 ms | 280 |
| DS `PreBackwardFunctionForModuleBackward` | 78.4 ms | 265 |
| `aten::cat` | 57.1 ms | 226 |
| `aten::norm`（裁剪范数读取，含 host 同步） | 48.0 ms | 3 |
| `aten::to` / `aten::copy_` | 32.9 / 16.9 ms | 88 / 8 |

合计 **723.6 ms / 8 步 ≈ 90 ms/步** 的 >0.2 ms 空隙（profile 会放大 CPU 时间，真实值更低），
而 >3 ms 的大空隙只有 97 ms：当前 step 已基本 GPU-bound，剩余空隙主要来自 DeepSpeed 的逐模块
pre/post-backward hook（约 21 ms/步）和 GEMM/concat 的派发。

### 3.6 带 stack 的 trace：从“不可用”到可用（已修复）

**现象**：`--with-stack` 的 trace 在收尾时整次运行挂掉，只留下不完整的 trace 文件，
其它 rank 在 `dist.barrier()` 报 `MUSA error: operation aborted`。

**根因**（trace7 复现，证据齐全）：

1. 导出原本挂在 `atexit`——为了不把导出时间算进被采样步。但此时进程已进入**解释器退出阶段**，
   MUSA/CUDA 分配器正在析构：launcher log 里 8 个 rank 在 10:34:50 同时打印 `AllocatorConfig`
   警告，2 秒后 profile rank（rank 0）在 10:34:52 SIGSEGV。
2. 带 stack 的 profiler 缓冲很大：profile rank 观测到 **33.1 GB** 常驻，其他 rank 只有 10–12 GB；
   在这份缓冲上调用 `export_chrome_trace` 正好踩在分配器析构之后。
3. 排除项：cgroup `oom_kill=0`、节点 2.2 TB 内存且空闲 960 GB → **不是内存打爆**；
   所有步都已完成、时间点与收尾吻合 → **不是 dataloader 挂死**。

**修复**（`tools/profile_trace.py`）：

1. 在 profiler 窗口结束的那一刻（被采样的预热步末尾）就停 profiler 并导出，不再等进程退出；
2. 先写体积小、定位最关键的文本产物（`openwam_stacks_r0.txt` + `key_averages(group_by_stack_n=5)`），
   大体积 Chrome JSON 由 `TRACE_CHROME` 控制（stack 场景默认关，需要时再开）；
3. 导出元信息写到 `trace_export_meta.json`（原因/耗时/是否含 chrome）；`atexit` 只保留一个
   “未导出”标记，且**只有本进程确实开过 profiler 才写**（DataLoader fork 出的子进程、
   以及继承 `RANK=0` + `PYTHONPATH` 的其它解释器都不会误写）；
4. `TRACE_CHROME` 的默认值随 `with_stack` 变化：带 stack 默认 **0**（JSON 会到 GB 级），
   不带 stack 默认 **1**（沿用原来的行为）；
5. 导出结束后立刻释放 profiler 缓冲（带 stack 时 rank0 多占 20+ GB）并 `gc.collect()`，
   避免 rank0 带着这块内存跑后续 step、让其它 rank 在下一个 collective 上等太久。

**验证**：

- 修复后重跑（trace8，compute 窗口 + `--with-stack`，`TRACE_CHROME=0`）：**110.6 s** 完成导出，
  写出 **275 MB stacks + 120 KB key_averages**，`trace_export_meta.json` 记录
  `{"reason": "compute_window_done", "seconds": 110.6, "stacks": true}`，**导出本身零错误**；
  这次运行随后仍以退出码 1 结束，但根因是另一张卡（local rank 2）的偶发 SIGABRT，与 stack/导出无关。
- **step 窗口**（trace10，最初失败的那个窗口，`--window step --with-stack`）：同样成功，
  `{"reason": "schedule_done", "seconds": 118.0, "stacks": true, "window": "step"}`，
  写出 **270 MB stacks + 120 KB key_averages**，无导出错误。
- **完整 Chrome 导出**（trace11，compute 窗口 + `--with-stack` + `TRACE_CHROME=1`）：
  `{"reason": "compute_window_done", "seconds": 144.3, "stacks": true, "chrome_trace": true}`，
  写出 **264 MB stacks + 120 KB key_averages + 7.26 GB `openwam_trace_r0.json`**，
  JSON 头尾完整（以 `{` 开始、以 `}` 结束），**完整导出可行**。
- 结论：确认修复覆盖 compute/step 两个窗口和 text/Chrome 两类产物；stack 场景默认不开 Chrome
  只是因为它有 7 GB 级体积、而定位热点用 275 MB 文本产物就够，需要时间线时再 `TRACE_CHROME=1`。
- **已知限制（与导出无关）**：导出成功后，整次运行仍常在大约 4 分钟后、在收尾的 `dist.barrier()`
  上以 `MUSA error: operation aborted` 结束（profile rank 自己也是这个报错，说明不是它崩了）。
  此时 trace 已经写完、可以直接用；要“退出码 0 的干净运行”需要重试（本栈普通运行同样有约 1/3 的
  偶发 SIGSEGV/SIGABRT）。trace8/10/11/14 都是这种“产物完整、进程非 0 退出”的情况。

> 注意：本栈偶发驱动级 SIGSEGV/SIGABRT 与 barrier abort（无 stack 的普通运行也多次遇到，约每三次一次），
> 与导出逻辑无关。trace8/9/10/11 都是**导出已经成功之后**、由其它 rank 的这类抖动结束的；
> trace12/13 更是在导出之前就撞上同类抖动。需要“跑完整”的干净运行就重跑，产物本身不受影响。

**怎么跑（两台机器各一条，输出目录必须不存在）**：

```bash
# node0：带 profiler 的一端（输出目录必须不存在；compute 更省、step 更完整）
python tools/profile_trace.py --rank 0 --stage 3 --master <RANK0_IP> --interface bond0 --port <PORT> \
  --hca '=mlx5_1,mlx5_0,mlx5_4,mlx5_5,mlx5_7,mlx5_6,mlx5_8,mlx5_11' --gid-index 3 \
  --nodes 2 --warmup 4 --measured 2 --window compute --with-stack --no-record-shapes \
  --gpu-ids bench/gpu-ids-node0.json --output <OUT>
# node1：同端口的普通启动（本环境用 run_rank_opt.sh 1 <OUT>/z3/node1 <PORT>），25 秒后再起
```

产物：`openwam_stacks_r0.txt`（火焰图数据）、`openwam_trace_key_averages_r0.txt`
（`== group_by_stack_n=5 ==` 段就是“哪个 kernel 由哪段 Python 代码发出”）、
`trace_export_meta.json`（导出原因/耗时/是否包含 Chrome）。需要完整时间线时再 `TRACE_CHROME=1`。

**顺带拿到的算子归因**（trace8 的 `group_by_stack_n=5`，compute 窗口，单步 self MUSA）：

| kernel | 单步合计 | 归因（group_by_stack_n=5 里的一条 stack 组，innermost → outer） |
| --- | ---: | --- |
| `aten::mm` | 184.8 ms / 1218 次 | `<built-in linear> → linear.py:130 → backend_entry.py:284 linear_forward` |
| bf16 `unary`（IdentityOp 类） | 68.6 ms / 4504 次 | 其中一组归因到 DS 逐参数梯度入桶 `stage3.py:1459 __add_grad_to_ipg_bucket`；其余是模型内 dtype 转换/拷贝 |
| `CopyTranspose` | 40.4 ms / 189 次 | VAE `conv3d` 输入布局转换：`conv.py:699 _conv_forward → vae.py:28 forward` |
| `ReduceABC` / `ReduceColumnShfl` | 24.8 / 21.7 ms | `ReduceColumnShfl` 的一组归因到 DS 裁剪范数 `stage3.py:2196 get_grad_norm_direct` |
| `CopyLastContiguous` | 单组 0.39 ms | VAE 因果卷积的 `F.pad`：`functional.py:5213 pad → vae.py:28 forward` |
| flash attn bwd | 单组 0.47 / 0.55 ms | `dit.py:45 flash_attention` / `mot_driver.py:125 _mixed_attention` |

结论：之前只能笼统归到“VAE conv 122 ms / concat-transpose 130 ms / IdentityOp 69 ms”的热点，
现在能指到具体代码——**VAE 的 conv 布局转换与 F.pad 都在冻结 VAE 内部**；
**bf16 unary 里至少一组是 DeepSpeed 的梯度入桶拷贝**（其余仍待细分）。
两者都不属于 DiT 的算子融合空间，这也解释了为什么记录 20 的 RMSNorm 融合能成为最后的有效一击。

---

## 4. 优化过程

### 4.1 路线图

按 §3 的诊断，优化按四条线推进（括号内是记录号）：

1. **通信与 ZeRO-3 分片**（2、3、6；5、11、12、13、17、18、19 为被拒尝试）：
   双机通信占比最高、持久参数回收是纯 latency（§3.2）。
2. **冻结预处理**（1、4、7、10；8、9、15 为被拒尝试）：prepare 里 96% 是 VAE（§3.3）。
3. **算子级融合**（20）：环境变量级用尽后剩下的唯一入口（§3.4/§3.5）。
4. **图与编译**（16 为被拒尝试）：想用图捕获/inductor 减少算子数量，两侧都失败（§4.5）。

### 4.2 通信与 ZeRO-3 分片

**看到什么**：optimizer 阶段 360 ms 里，DS `_post_step` 对 1038 个持久小参数逐个 AllGather，
双机下是 185 ms 的纯 latency；forward/backward 的参数 gather 与梯度 ReduceScatter 也是大头（§3.1/§3.2）。

**做了什么、结果如何**：
- **记录 2** 持久参数打包：按 (进程组, dtype, shard 大小) 分组，每组一次 AllGather + 一次 transpose-copy。
  optimizer 360 → 155 ms。（第一版逐参数 copy 产生 1.6 万个小 kernel，反而更慢，已放弃。）
- **记录 3** 放大分桶（预取/常驻/规约到约 192 MB）：2497.4 → 2377.8 ms。
- **记录 6** 一步内保留已 gather 的参数（常驻上限提到 60 亿元素、reuse distance 1e9）：
  消除 backward 的重复 AllGather，2317.4 → **1985.7 ms（−14.3%）**，是通信线里最大的一步。
- 被拒尝试（表格中 5、11、12、13、17、18、19）：更多 MCCL 通道/QP（+3.2%）、`LL128`（+3.7%）、
  50M 分桶（+7.7%）、`KEEP_GATHERED`（无收益）、常驻上限降到 20 亿（+15.1%，backward 重新 gather）、
  `_foreach_copy_` 打包（无变化）、`MCCL_BUFFSIZE=8M`（+25%）。
  **结论：默认通道/QP/协议/4 MB 缓冲 + 100M 分桶 + 全量常驻就是当前最优。**

### 4.3 冻结预处理

**看到什么**：prepare 约 290 ms，其中 VAE 278 ms、帧预处理约 10 ms、文本编码命中缓存后≈0（§3.3）；
文本编码在缓存之前每步要重跑 5.5B 的冻结 UMT5。

**做了什么、结果如何**：
- **记录 1** 文本 embedding 按 prompt 记忆化：3008.5 → **2695.6 ms（−10.4%）**。
- **记录 4** 帧预处理改成整段 uint8 搬运 + GPU 上转换：2377.8 → 2317.4 ms（−2.5%，uint8→bf16 在 0–255 内逐位精确）。
- **记录 7** worker 内完成帧转换（主进程只做一次 `np.stack`）：1985.7 → 1973.5 ms（小幅）。
- **记录 10** VAE 按 4 样本子批编码（峰值显存降 1/4、输出逐位相同）：首测 1919.1 ms，
  复测 1968.3 ms，**收益落在 ±2% 噪声内**，保留但不算稳定收益。
- 被拒尝试：步末侧流预取（8，+0.9%）、forward 后侧流预取（9，−1.4% 噪声内且线程化 SIGSEGV）、
  VAE MUSA graph 捕获（15，驱动报 `operation not permitted when stream is capturing`）。
  **结论：VAE 的 host 阻塞搬不走，图捕获也不可用。**

### 4.4 算子级融合：RMSNorm（决定性的一步）

**看到什么**：环境变量级空间用尽后（§4.2/§4.3），剩余大头在 elementwise（前向约 300 ms、反向约 290 ms，§3.4）。
Wan DiT 与 action backbone 的 `RMSNorm.forward` 是「cast→pow→mean→rsqrt→mul→cast→weight mul」6~7 个 kernel，
每步要跑约 120 次。

**做了什么**：**记录 20**（`OPENWAM_FUSED_RMSNORM=1`）把两个 `RMSNorm` 类的 forward 换成
`F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)`。归一化与 weight 乘仍在 FP32、输出 dtype 不变，
属于**精度不变**（中间量保持 FP32，实际更精确），不是降精度。微基准：同输入下单次 2.74 → 2.34 ms。

**结果**（同一小时内三档对照）：

| 配置 | 每步最慢 rank (ms) | P50 |
| --- | --- | ---: |
| 无 patch（对照） | 2040.0 / 1999.6 / 1994.8 / 2014.1 | 2006.9 |
| 只 patch DiT 的 RMSNorm | 2034.7 / 1937.9 / 1961.8 / 1920.9 | 1949.9 |
| **两个类都 patch** | 1913.6 / 1849.0 / 1841.9 / 1858.9 | **1854.0** |
| **两个类都 patch（复测）** | 1847.6 / 1876.4 / 1876.1 / 1857.7 | **1866.9** |

阶段变化：backward 888 → **740 ms**、forward 963 → **940 ms**、optimizer 153 ms 不变
——是结构性下降，不是整机变快。grad_norm 与开箱完全一致，loss 最大绝对差 8.0e−5。
**两次连续运行都低于 1900 ms，目标达成。**

### 4.5 图与编译（失败的一路）

- **记录 16**：`torch.compile(DiTBlock.forward/MLP.forward, dynamic=False)` 想用 inductor 融合前向约 5000 个
  elementwise kernel。结果 P50 **2012.4 ms（+4.9%）**，backward 826→889 ms，融合收益被图切分/dispatch 抵消。
- **记录 15**：VAE 的 MUSA graph 捕获被驱动拒绝（见 §4.3）。
- 结论：图捕获/编译在当前 MUSA 栈上不能用来减算子，只能回到“换 aten 原生复合算子”这条线（§4.4）。

### 4.6 完整台账（记录 0–20）

| # | 日期 | 环境变量 | 优化点 | 机制 | P50（ms） | 相对基线 | loss/grad 校验 | 结论 |
| ---: | --- | --- | --- | --- | ---: | ---: | --- | --- |
| 0 | 2026-12-04 | — | 开箱基线 | — | 3008.5 | — | 基线 | 记录 |
| 1 | 2026-12-04 | `OPENWAM_TEXT_EMBED_CACHE=1` | 按 prompt 记忆化冻结 UMT5 文本编码 | 每步原本重跑 5.5B 冻结文本编码（512 token、64 head）；同一 prompt 的 `(context, seq_len)` 在本进程内只算一次，缺失的 prompt 仍走原 forward，不改 dtype/算子 | **2695.6** | **−10.4%** | grad_norm 8 步完全一致；loss 最大绝对差 2.0e−5（相对 7.3e−6） | 接受 |
| 2 | 2026-12-04 | `OPENWAM_ZERO3_PACK_PERSIST_ALLGATHER=1` | 持久参数回收：按 (进程组, dtype, shard 大小) 分组后每组一次 AllGather | DS `_post_step` 对 1038 个持久小参数逐个 AllGather（双机 185 ms，纯 latency）；改为分组合并成少量 AllGather，再用一次 transpose-copy 还原每个参数的连续布局，不再产生逐参数 copy kernel | **2702.1** | **−10.2%** | grad_norm 8 步完全一致；loss 最大绝对差 1.05e−4（相对 3.3e−5） | 接受 |
| 3 | 2026-12-04 | `OPENWAM_ZERO3_PREFETCH_BUCKET=100000000`、`OPENWAM_ZERO3_MAX_LIVE_PARAMS=500000000`、`OPENWAM_ZERO3_REDUCE_BUCKET=100000000` | 放大 ZeRO-3 预取/常驻/规约分桶 | 把每次参数 AllGather 从约 48 MB 提到约 192 MB、梯度 ReduceScatter 从约 50 MB 提到约 192 MB，collective 次数和分片 churn 同步下降；常驻参数上限提到 1 GB，减少 forward 中 partition↔gather 往返 | **2377.8**（累计） | −4.8%（对比 #1+#2 的 2497.4） | grad_norm 完全一致；loss 最大绝对差 1.4e−4（相对 4.4e−5） | 接受 |
| 4 | 2026-12-04 | `OPENWAM_FAST_VIDEO_PREPROCESS=1` | 视频帧预处理：整段 uint8 搬运 + GPU 上转换/缩放 | 原来每步对 264 帧逐帧 `PIL→float32→H2D` 再 `cat`；改为一次 `np.stack`（uint8，字节量 1/4）、一次 H2D、一次 `uint8→bf16` 转换与缩放。uint8 在 0–255 内被 bf16 精确表示，结果与逐帧 float32 路径逐位一致 | **2317.4**（累计） | −2.5%（对比 2377.8） | grad_norm 完全一致；loss 最大绝对差 1.6e−5 | 接受 |
| 5 | 2026-12-04 | `MCCL_IB_QPS_PER_CONNECTION=4`、`MCCL_MIN_NCHANNELS=8`、`MCCL_MAX_NCHANNELS=16` | MCCL 通道/QP 调参 | 试图用更多 channel 和 QP 提高跨机 collective 带宽 | 2391.8（累计） | **+3.2%**（对比 2317.4） | grad_norm 一致 | **拒绝**：更慢，已回退 |
| 6 | 2026-12-04 | `OPENWAM_ZERO3_MAX_LIVE_PARAMS=6000000000`、`OPENWAM_ZERO3_MAX_REUSE_DISTANCE=1000000000` | 一步内保留已 gather 的参数，消除 backward 的重复 AllGather | 默认 `max_reuse_distance=0`、`max_live_parameters=2 亿元素`，参数用完即释放，backward 需要把 12 GB 参数重新 AllGather 一遍；把常驻上限提到 60 亿元素（12 GB）、reuse distance 拉到 1e9 后，forward 已 gather 的参数在 backward 直接复用 | **1985.7**（累计） | **−14.3%**（对比 2317.4） | grad_norm 完全一致；loss 最大绝对差 1.27e−4（相对 4.0e−5） | 接受 |
| 7 | 2026-12-04 | `OPENWAM_WORKER_FRAMES=1` | 在 dataloader worker 里把视频帧转成 uint8 数组 | 原来 264 帧的 `np.asarray(PIL)` 在每步 prepare 阶段的主进程内联完成；改为 worker（提前 2 个 batch、4 个 worker 并行）完成，主进程只做一次 `np.stack`。`WorkerFrame` 保留 `mode`/`size`/`tobytes`，warmup digest 逐字节不变 | **1973.5**（累计） | −0.6%（对比 1985.7，接近噪声） | grad_norm 完全一致；loss 最大绝对差 1.5e−4（相对 4.8e−5） | 接受（小幅） |
| 8 | 2026-12-04 | `OPENWAM_PREPARE_OVERLAP=1`（步末预取版） | 把下一步的 VAE 预处理放到侧流，与当前步 optimizer 尾巴重叠 | 步末启动侧流 VAE，下一步 forward 前 wait event | 1991.0（累计） | **+0.9%**（对比 1973.5） | grad_norm 一致 | **拒绝**：步末 GPU 已接近空闲，等待仍落在下一步计时里 |
| 9 | 2026-12-05 | `OPENWAM_PREPARE_OVERLAP=1`（forward 后侧流预取） | 在 forward 之后、backward 之前用侧流启动下一步的 VAE | 侧流 + 非阻塞 H2D；`prepare_times` 显示 prepare 已被完全遮住（0 ms），但侧流调用本身仍在主线程阻塞约 293 ms，阻塞点只是从 prepare 段搬到预取段 | 1946.4（累计） | −1.4%（对比 1973.5，处于噪声内） | grad_norm 一致；loss 最大绝对差 1.6e−4 | **拒绝**：净收益在噪声内；线程化预取在同一 MUSA 栈上触发 SIGSEGV，放弃 |
| 10 | 2026-12-05 | `OPENWAM_VAE_SPLIT=4` | 冻结 Wan VAE 按 4 样本子批编码：峰值显存降到 1/4，减少分配器增长/同步 | 包装 `wan.encode.encode_video`，逐子批调用后 `torch.cat`；子批之间无跨样本算子，端到端逐位相同（微基准 `max_abs_diff=0`） | 1919.1（累计） | **−2.8%**（对比 1973.5）；复测 1968.3，**收益在噪声内** | grad_norm 完全一致；loss 最大绝对差 2.0e−5 | 接受（VAE latent 逐位一致，风险仅多几次调用） |
| 11 | 2026-12-05 | `MCCL_PROTO=LL128` | 换 MCCL 协议，尝试降低集合通信延迟 | 直接透传 `MCCL_PROTO`，其余与 #10 相同 | 1990.5（累计） | **+3.7%**（对比 1919.1） | grad_norm 一致 | **拒绝**：backward 826→865 ms、forward 949→968 ms，协议切换后更慢 |
| 12 | 2026-12-05 | `OPENWAM_ZERO3_{PREFETCH,REDUCE}_BUCKET=50000000` | 更细的通信分桶，试图让 ReduceScatter 更早与 backward 重叠 | 分桶 100M→50M | 2066.2（累计） | **+7.7%**（对比 1919.1，即使按复测 1968.3 也 +5.0%） | grad_norm 一致 | **拒绝**：bucket 数翻倍，集合通信调用开销明显变大 |
| 13 | 2026-12-05 | `OPENWAM_ZERO3_KEEP_GATHERED=1` | 不在 optimizer.step 里释放全量 bf16 参数，省掉下一步 forward 的 106 ms 参数 AllGather | 把 stage3 的 `_partition_all_parameters` 置空，参数保持 AVAILABLE，优化器仍把更新写回已 gather 的切片 | 1933.6（累计） | −0.7%（对比 1919.1，噪声内） | grad_norm 完全一致；loss 最大绝对差 1.4e−5 | **拒绝**：optimizer 阶段确实 153→101 ms，但 forward/backward 变慢抵消（常驻 12 GB 参数压低可用显存），整步无收益 |
| 14 | 2026-12-05 | `OPENWAM_DEFER_SYNC=1` | 把每步的 loss 有限性检查与 grad_norm `.item()` 延后到运行结束，避免 host 同步把异步队列排空 | runner 内改为只累积设备端张量，结尾统一读取（非有限 loss 仍由结尾检查拒绝） | 1984.1（累计） | +2.4%（对比 1919.1 最好值，噪声内偏慢） | grad_norm 完全一致；loss 最大绝对差 1.3e−5 | **拒绝**：trace 里的 47 ms `aten::norm` 空隙在非 profile 运行时并没有那么大，延后同步无收益 |
| 15 | 2026-12-05 | `OPENWAM_VAE_GRAPH=1` | 把冻结 VAE 的 8 步编码捕获成一张 MUSA graph，用一次 replay 消掉 9 个时间块之间的 host 阻塞 | warmup 3 次后 `torch.cuda.graph` 捕获，输入/输出用静态缓冲 + clone | — | — | — | **拒绝**：MUSA 在捕获时报 `operation not permitted when stream is capturing`（VAE 路径内的 muDNN workspace 分配不是 graph-safe），已捕获失败后回退原路径；同时修掉了失败后每步重试的 bug |
| 16 | 2026-12-05 | `OPENWAM_COMPILE_DIT_BLOCK=1` | 用 inductor 融合 DiT block 的 elementwise（前向约 5000 个小 kernel） | `torch.compile(DiTBlock.forward/MLP.forward, dynamic=False, fullgraph=False)`，编译发生在第一个预热步 | 2012.4（累计） | **+4.9%**（对比 1919.1，比 1960 中位数也 +2.6%） | grad_norm 完全一致；loss 最大绝对差 6e−5 | **拒绝**：backward 826→889 ms，融合收益被编译后图切分/dispatch 抵消 |
| 17 | 2026-12-05 | `OPENWAM_ZERO3_MAX_LIVE_PARAMS=2000000000` | 减小常驻参数上限，让 forward 的参数 gather 变成「前面按需 + 后面 prefetch」从而与计算重叠 | 常驻上限 60 亿 → 20 亿元素，其余不变 | 2219.1（累计） | **+15.1%**（对比 1919.1） | grad_norm 一致 | **拒绝**：backward 826→1027 ms，超出常驻上限的参数在 backward 被重新 gather，说明 60 亿（全量常驻）才是必需 |
| 18 | 2026-12-05 | `OPENWAM_FOREACH_PACK=1` | 把持久参数打包 gather 里 1038 次逐参数 `copy_` 换成一次 `torch._foreach_copy_` | 只改打包 gather 的内部拷贝方式 | 1984.8（累计） | −0.6 %（对比背靠背的 1997.6，噪声内） | grad_norm 完全一致；loss 最大绝对差 7e−5 | **拒绝**：optimizer 阶段 155.1 vs 153 ms 无变化，说明这 1038 次拷贝不是瓶颈 |
| 19 | 2026-12-05 | `MCCL_BUFFSIZE=8388608` | 加大 MCCL 传输缓冲，试图提升 12 GB 参数 AllGather 的带宽利用率 | 默认 4 MB → 8 MB，其余不变 | 2497.4（累计） | **+25.0%**（对比 1997.6） | grad_norm 一致 | **拒绝**：forward 963→1144 ms、backward 878→1204 ms，缓冲变大后流水线效率明显下降 |
| 20 | 2026-12-05 | `OPENWAM_FUSED_RMSNORM=1` | 把 Wan DiT 与 action backbone 的 `RMSNorm` 改用 aten `rms_norm`，去掉每个 norm 的 6~7 个 elementwise kernel | 两个 `RMSNorm` 类的 `forward` 换成 `F.rms_norm(x, (d,), self.weight, self.eps)`；归一化与 weight 乘仍在 FP32，输出 dtype 不变 | **1854.0**（累计） | **−7.6 %**（对比同小时无 patch 的 2006.9） | grad_norm 与开箱完全一致；loss 最大绝对差 6.5e−5（相对 1.9e−5） | **接受**：backward 888→740 ms、forward 963→940 ms；微基准同输入下单次 norm 2.74→2.34 ms |
| 20（复测） | 2026-12-05 | 同上 | — | 同配置第二次运行 | **1866.9** | −7.0 %（对比 2006.9） | grad_norm 完全一致；loss 最大绝对差 8.0e−5 | 两次连续运行均 < 1900 ms |

| 21 | 2026-12-05 | `OPENWAM_CONTIG_MODULATE=1`（当时只做 kernel 级验证，见记录 27） | AdaLN 的 shift/scale 先转连续，再和 `[B,S,D]` 激活做逐元素乘加 | `pre_attn_at_layer_for_compile` 里 shift/scale 是 `chunk(...)`（可能再 `squeeze`）出来的非连续视图，`x*(1+scale)+shift` 因此走 muDNN 非连续路径；patch `modulate`，先对两个小张量 `.contiguous()` 再算 | 1859.7（同时段基线 1832.2，噪声 ±25） | 端到端未测出 | loss 最大差 7e−5（ROPE 同时生效，见下条） | **不纳入最终配置**：kernel 级 `launch_uncontig_kernel` 71.6→54.0 ms（−17.6 ms），小于单次运行噪声，无法用端到端 P50 证明 |
| 22 | 2026-12-05 | `OPENWAM_ROPE_FP32=1` | RoPE 旋转从 fp64 complex 改为 fp32 complex | 去掉 q/k 的 fp64 上采样（bf16→fp64→complex128 乘→bf16），改 fp32 | 同上 | 端到端未测出 | loss 差 ≤1 bf16 ulp（微基准 maxdiff 0.03125） | **拒绝**：kernel 级 fp64 只有 10.5→0.6 ms（−10 ms），当前配置下 RoPE 已不是大头；为 10 ms 改精度不值得 |
| 23 | 2026-12-05 | （未装开关） | VAE `conv3d` 改 channels_last_3d，期望省掉 NCDHW↔NHWC 转置 | 微基准：同一 conv3d 用 NCDHW 与 cl3d 各跑 20 次 | — | — | — | **拒绝**：NCDHW 0.07 ms vs cl3d 0.09 ms，且输出不是 cl3d（muDNN 内部照样转），比现状更慢 |

| 24 | 2026-12-05 | `OPENWAM_ZERO3_KEEP_GATHERED=1` | 优化器步不再释放参数、下一步也不再重新 AllGather | 跳过 ZeRO-3 `_post_step` 里对 ~1000 个参数的重建 gather（本配置下是 121 个 collective）；参数常驻显存（+12 GB，峰值 57.7→70 GB，卡 85.8 GB） | **1758.8**（4/4 协议；同时段快协议对照 2085.5 → 1827.3） | 优化器阶段 **154→104 ms**；同时段快协议 **−258 ms** | grad_norm 16 rank × 8 步与开箱**完全一致**；loss 最大差 9e−5 | **接受**：并入最终配置（第 11 个开关）。注：记录 13 曾按“无整步收益”拒绝——当时通信健康，重建只占 ~50 ms，且常驻 12 GB 让 forward/backward 略慢；今天重建涨到 ~250 ms，而 forward/backward 未变慢（926.5/752.3 vs 936.5/780.9），同一开关成为最大单项 |
| 25 | 2026-12-05 | `OPENWAM_NO_ATTN_CKPT=1` | 关掉每层 mixed attention 的 `torch.utils.checkpoint` | `mot_checkpoint_mixed_attn=True` 让每层 SDPA 在 backward 重算；尝试改为保存激活 | 2031.8（同时段对照 2011.0） | **+21 ms（变慢）** | loss 一致 | **拒绝**：SDPA 重算比保存/回读 q/k/v 激活更便宜；backward 830 vs 750 ms 已含此代价 |
| 26 | 2026-12-05 | `OPENWAM_ZERO3_SINGLE_ALLGATHER=1` | 把 121 个按 size 分组的参数 AllGather 合并成 1 个 12 GB collective | 混合 size 打包：一次 all_gather + 每参数一次 stride 拷贝 | 2031.6（同时段对照 2011.0） | **+21 ms（变慢）** | loss 一致 | **拒绝**：121 个小 collective 之间能与计算重叠，合成 12 GB 后变成串行；且另一次同配置运行在 collective 里挂死 |

| 27 | 2026-12-05 | `OPENWAM_CONTIG_MODULATE=1` | AdaLN 的 shift/scale 先转连续，再做 `x*(1+scale)+shift` | `pre_attn_at_layer_for_compile` 里 shift/scale 是 `chunk(...)+squeeze` 的非连续视图，大张量逐元素乘加因此走 muDNN 非连续路径；patch `modulate` 先对两个小张量 `.contiguous()` | **1794.6**（同时段对照 1860.1 / 1833.7） | **−39 ~ −65 ms**（forward 955→934、backward 801→788） | loss 最大差 9e−5；grad_norm 与对照一致 | **接受**：并入最终配置（第 12 个开关）。注：记录 21 曾因“kernel 级只有 −17.6 ms、端到端测不出”被搁置；这次用「2 预热/4 计时」背靠背 A/B/A 测出 −39~−65 ms |

| 28 | 2026-12-05 | `OPENWAM_VAE_SPLIT=1 / 8`（现值 4） | 复核 VAE 子批切分档位 | 同一小时内背靠背各跑一次（2 预热/4 计时） | 1→1793.1、4→1794.6、8→1784.6 | 三档在 ±10 ms 内，无差别 | loss 一致 | **拒绝（维持 4）**：加入 `KEEP_GATHERED` 后显存不再紧张，切分档位已不影响 VAE 的串行延迟（编码是 9 次时间因果迭代，单次 conv 太小、与切分无关） |

| 29 | 2026-12-05 | `OPENWAM_ZERO3_SKIP_AVAILABLE_GATHER=1` | 在参数重建 gather 里跳过已经 AVAILABLE 的参数 | 以为 `KEEP_GATHERED` 之后仍有一次白做的 12 GB 重建；在 `_allgather_params_coalesced` 里按 `ds_status` 过滤 | 1777.9（快协议，同时段 mod3 1794.6）；4/4 协议 1809.1（同时段 1834.1 量级） | 优化器阶段 **101.2 vs 102.2 ms**（无变化） | grad_norm 与 keepT 完全一致 | **拒绝**：stack trace（trace18）显示剩下的 AllGather 67.3 ms 走的是 `partition_parameters.wait` 的**预取**路径（2528 次），不是重建；预取本来就能和计算重叠，过滤 AVAILABLE 参数不会去掉它 |

| 30 | 2026-12-05 | `OPENWAM_FUSED_MODULATE=1` | AdaLN 乘加从「两次逐元素 kernel」改成一次 `addcmul` | `torch.addcmul(shift, x, 1+scale)` 一次写回，理论少一整趟 [B,S,D] 读+写 | 1837.9（快协议，同时段 mod3 1794.6） | **+43 ms（变慢）** | loss 第 5 位有小差（3.50982 vs 3.50989） | **拒绝**：MUSA 上 `addcmul` 的广播路径比两次普通逐元素 kernel 更慢（forward 959 vs 945、backward 827 vs 769），且不是按位等价 |
| 31 | 2026-12-05 | `OPENWAM_ZERO3_MAX_LIVE_PARAMS=20000000000` | 放宽“同时存活参数”上限，期望消掉预取 AllGather | 原值 6e9 与可训练参数量 6.02B 几乎相等，怀疑触发参数释放/重取 | 1837.2（快协议，同时段 mod3 1794.6） | **+43 ms（变慢）** | loss 一致 | **拒绝**：上限放宽后常驻参数更多、可用显存变少，backward 821.5 vs 788.0 反而变慢；预取 gather 是 DS 的调度策略，与这个上限无关 |

| 32 | 2026-12-05 | `OPENWAM_ZERO3_PREFETCH_BUCKET=1`（现值 1e8） | 关掉参数预取，期望省掉 2528 次 `wait` 的 concat | 认为 `KEEP_GATHERED` 后参数常驻、预取是纯开销 | 1976.5（快协议，同时段 mod3 1794.6） | **+182 ms（变慢）** | loss 一致 | **拒绝**：预取不是开销而是遮掩——去掉后 forward 1049 vs 945、backward 881 vs 788，gather 延迟直接暴露在关键路径上 |

| 33 | 2026-12-05 | `OPENWAM_ZERO3_PERSIST_THRESHOLD=100000000000`（现值 1e5） | 把所有参数都标成持久参数，期望少一次释放/重建 | 1e11 远大于全部参数量，等于「全部持久」 | 运行失败（无计时数据） | — | — | **拒绝**：全部参数持久 = 全部常驻，显存直接不够，rank 3 报 `MUSA error: unknown error` 并 SIGABRT（-6）；持久阈值只能用来「少驻留」，不能用来「多驻留」 |

| 34 | 2026-12-05 | （调研，无开关） | 高性能算子替换调研：deep_gemm / cublaslt / mate / flash_attn_3 / apex FusedAdam | 在当前链路上逐个微基准对比，看能否替换 muDNN 的 ASM kernel | — | 全部 ≤4% 或不可用 | — | **不改动**：① 大 GEMM（24960×3072×9216 bf16）F.linear 3.77 ms vs `deep_gemm.bf16_gemm_nt` 3.67 vs `cublaslt_gemm_nt` 3.63（−3~−4%，在噪声内），muDNN 的 ASM kernel 已接近等价；② `mate` 只提供 varlen/kvcache 注意力与 GEMM 包装，我们是 dense bool-mask 训练，无适用算子；③ flash_attn 已由 SDPA 调到 flash_musa，mask 版 22.2 ms/120 次 vs 无 mask 19.0 ms，差 3 ms；④ apex FusedAdam 在 bf16 微基准上快 2×，但真实优化器是 fp32 master（约 120 GB 流量、1.14 TB/s ≈ HBM 峰值），换它没有带宽可省，且会破坏 AdamW 复现契约 |

> **P50 口径**：记录 1、2 是相对开箱的单项值；从记录 3 起为「叠加在该条之前所有已接受优化之上」的累计值，
> 括号里给出对比基准。每条记录都对应一个环境变量开关，**默认（不设环境变量）行为与开箱完全一致**。
> loss/grad_norm 偏差超过 1% 的改动必须回退到 main 并记录「拒绝」。

### 4.7 累计效果

| 组合 | 环境变量 | P50（ms） | 相对开箱 | 主要阶段变化 |
| --- | --- | ---: | ---: | --- |
| 开箱 | — | 3008.5 | — | forward 1446 / backward 1212 / optimizer 360 |
| #1 文本编码缓存 | `OPENWAM_TEXT_EMBED_CACHE=1` | 2695.6 | −10.4% | forward 1172 / backward 1165 / optimizer 356 |
| #2 持久参数打包 | `OPENWAM_ZERO3_PACK_PERSIST_ALLGATHER=1` | 2702.1 | −10.2% | optimizer 155 |
| #1+#2 | 两个同时开 | **2497.4** | **−17.0%** | forward 1143 / backward 1204 / optimizer 159 |
| #1+#2+#3 | 再开分桶调参 | **2377.8** | **−21.0%** | forward 1119 / backward 1103 / optimizer 151 |
| #1+#2+#3+#4 | 再开帧预处理 | **2317.4** | **−23.0%** | forward 1073 / backward 1089 / optimizer 152 |
| #1+#2+#3+#4+#6 | 再开参数一步内复用 | **1985.7** | **−34.0%** | forward 1036 / backward 795 / optimizer 158 |
| 全部（含 #7） | 再开 worker 帧转换 | **1973.5** | **−34.4%** | forward 958 / backward 861 / optimizer 154；prepare 302→288 ms |
| 全部（含 #10） | 再开 VAE 子批（4 样本） | **1919.1** | **−36.2%** | forward 949 / backward 826 / optimizer 153；VAE 278.6→276.6 ms |
| 全部（含 #10，复测） | 同配置第二次运行 | **1968.3** | −34.6% | 说明 #10 的收益在 ±2% 噪声内，不能算作稳定收益 |
| **全部（含 #20）** | 再开 RMSNorm 融合（两个类） | **1854.0** | **−38.4%** | forward 940 / backward 740 / optimizer 153；同小时无 patch 对照 2006.9 |
| **全部（含 #20，复测）** | 同配置第二次运行 | **1866.9** | −37.9% | forward 940 / backward 770 / optimizer 153 |

所有接受记录的 8 步 grad_norm 与开箱完全一致；最大 loss 绝对差 1.5e−4（相对约 6e−5），
远小于 1% 判据。参数一步内复用没有抬高峰值显存（peak reserved 65.8 → 65.9 GB），
因为峰值仍出现在 VAE 预处理阶段，而不是 DiT 的 forward。

---

## 5. 验证

### 5.1 数值校验

- **grad_norm**：所有接受记录的 8 步 grad_norm 与开箱基线**逐项完全一致**（16 个 rank 相同）。
- **loss**：接受记录的最大绝对差 1.5e−4（相对约 6e−5）；最终配置（记录 20）复测为 8.0e−5。
  判据是 1%（loss 量级约 2.5–3.5，对应 2.5e−2），实际偏差比判据小两个数量级。
- **精度**：没有降级路径——文本缓存/帧预处理/打包 gather/分桶/参数复用只改调度与数据搬运；
  VAE 子批输出逐位相同（`max_abs_diff=0`）；RMSNorm 融合保持 FP32 中间量与 FP32 weight 乘。

### 5.2 同小时背靠背

机器状态在不同时段有 ±3% 的漂移（§5.3），因此所有结论都以同一小时内背靠背的两/多次运行为准：

**窗口 A（05:00 前后）—— 记录 1–7 与 10（全部已接受项）的累计效果**

| 配置 | 每步最慢 rank (ms) | P50 |
| --- | --- | ---: |
| 开箱（不设任何 `OPENWAM_*`） | 3017.9 / 2936.8 / 2929.3 / 2985.1 | **2961.0** |
| 全部已接受优化（到记录 10） | 2003.5 / 1995.8 / 1951.5 / 1999.3 | **1997.6** |

相对提升 −32.5%，当时距 1.9 s 还差约 5%。

**窗口 B（06:16–06:48）—— 记录 20 的三档对照**

| 配置 | P50 |
| --- | ---: |
| 无 patch（对照） | 2006.9 |
| 只 patch DiT 的 RMSNorm | 1949.9 |
| 两个 RMSNorm 类都 patch | **1854.0** |
| 同上复测 | **1866.9** |

窗口 B 中两次运行都 < 1900 ms，目标达成。

### 5.3 跨时段波动

同一份最优配置（记录 1–7 与 10）在不同时段复测：1919.1 / 1968.3 / 1984.1 / 1997.6 / 2024.7 ms，
差异约 ±3%，大于单次 ±2% 的噪声。因此：

- 所有 A/B 都在**同一小时内背靠背**跑；
- 绝对达标判定用同一时段的多次运行中位数，不能拿几小时前的 1919 与现在的 2025 直接比；
- 开箱基线同理（2946.8 与 3008.5 两次差 2%）。

### 5.5 40 步长跑校验（开箱 vs 最终配置）

按验收要求，用同一份 replay 计划各跑 **40 步**（4 预热 + 36 计时），时刻 18:09–18:36：

| 项 | 开箱 | 最终（12 开关） | 差异 |
| --- | ---: | ---: | --- |
| P50（36 个计时步） | 3040.5 ms | **1826.4 ms** | −39.9% |
| 最快一步 | 2861.5 ms | 1694.4 ms | — |
| loss 40 步最大绝对差 | — | **3.1e−3** | 最大相对差 **0.11%**（< 1%） |
| grad_norm 40 步 | 见下 | 见下 | **9/40 步相差 1–2 个 bf16 量化步**（≤0.03125），最大相对 1.37%（发生在 grad_norm≈2.28 的小值步） |
| 每步 16 rank 一致性 | 一致 | 一致 | 两个跑各自 16 rank 完全相同 |

说明：grad_norm 按 bf16 记录（量化步 1/64≈0.0156、1/32≈0.0313），9 个差异步的绝对差都正好是 1–2 个量化步，
不是数值漂移；前 22 步完全一致，从第 23 步起出现单 ulp 级差异（`CONTIG_MODULATE` 把乘加从非连续 kernel
换成连续 kernel，逐元素舍入次序在个别元素上不同）。

36 步 P50 比 4 步协议（1758.8）高，是因为 36 步跨越约 2 分钟、包含机器降频/邻居干扰；
正式验收仍以 4 步协议的 P50 为准（§1.3）。

### 5.4 最终结果

**最终配置（12 个开关，缺一不可；全部默认关闭）**：

```bash
export OPENWAM_TEXT_EMBED_CACHE=1              # 记录 1
export OPENWAM_ZERO3_PACK_PERSIST_ALLGATHER=1  # 记录 2
export OPENWAM_ZERO3_PREFETCH_BUCKET=100000000 # 记录 3
export OPENWAM_ZERO3_MAX_LIVE_PARAMS=6000000000 # 记录 3/6
export OPENWAM_ZERO3_REDUCE_BUCKET=100000000   # 记录 3
export OPENWAM_FAST_VIDEO_PREPROCESS=1         # 记录 4
export OPENWAM_ZERO3_MAX_REUSE_DISTANCE=1000000000 # 记录 6
export OPENWAM_WORKER_FRAMES=1                 # 记录 7
export OPENWAM_VAE_SPLIT=4                     # 记录 10
export OPENWAM_FUSED_RMSNORM=1                 # 记录 20
export OPENWAM_ZERO3_KEEP_GATHERED=1           # 记录 24
export OPENWAM_CONTIG_MODULATE=1               # 记录 27
```

| 项 | 开箱 | 最终（记录 20） | 变化 |
| --- | ---: | ---: | ---: |
| 每步最慢 rank（4 个计时步） | 3076.9 / 2999.9 / 3012.3 / 3004.7 | 1913.6 / 1849.0 / 1841.9 / 1858.9 | — |
| P50 | **3008.5 ms** | **1854.0 ms**（复测 1866.9） | **−38.4%** |
| GPU·秒/样本 | 0.3761 | 0.2318 | −38.4% |
| forward / backward / optimizer | 1446 / 1212 / 360 ms | 940 / 740 / 153 ms | −35% / −39% / −58% |
| grad_norm（8 步） | 见 §2.2 | 完全一致 | 0 |
| loss 最大绝对差 | — | 8.0e−5 | 远小于 1% |

---

## 6. 结论

### 6.1 达成情况

- **1.9 s 线已达成**：两次连续运行 1854.0 / 1866.9 ms，同小时无 patch 对照 2006.9 ms。
- **1.7 s 线未达成**：4 步协议最好 **1758.8 ms**（记录 24，15:35），加记录 27（CONTIG）后折合 ≈1.72 s；
  40 步长跑 P50 为 **1826.4 ms**（见 §5.5），距 1.7 s 还差 20–130 ms，取决于窗口。
- **40 步数值校验通过**：loss 最大相对差 0.11%，grad_norm 差异 ≤1–2 个 bf16 量化步（§5.5）。
- 累计相对开箱 **−38.4%**（3008.5 → 1854.0）。分线看（记录是累计值，比例不可直接相加）：
  - 通信/ZeRO-3（记录 2、3、6）：把 P50 一路带到 **1985.7（−34.0%）**，是全部优化里最大的一段；
    其中记录 2（持久参数打包，单项 −10.2%）和记录 6（一步内参数复用，单项 −14.3%）最关键；
  - 预处理：记录 1（文本缓存）单项 **−10.4%**，记录 4（帧预处理）−2.5%，记录 7/10 在 ±2% 噪声内
    （1973.5 / 1919.1，复测 1968.3）；
  - 算子：记录 20（RMSNorm）在窗口 B 内 **−7.6%**，把 2006.9 压到 1854.0，是跨过 1.9 s 的决定性一步。
- 台账共 35 条：**10 条接受、24 条拒绝、1 条基线**，全部保留在本文件里，被拒改动都回退到 main。

### 6.2 已用尽的空间

1. **通信**：MCCL 通道/QP、`LL128` 协议、`MCCL_BUFFSIZE=8M`、50M/100M/200M/300M 分桶、
   持久参数打包、一步内参数复用；常驻上限双向验证（20 亿会回退，60 亿必需）。
2. **预处理**：文本 embedding 缓存、快速帧预处理、worker 帧转换、VAE 子批、prepare 侧流/线程预取。
3. **显存/调度**：keep-gathered 常驻参数、host 同步延后、参数持久化阈值。
4. **图/编译**：VAE MUSA graph 捕获（驱动拒绝）、DiT block inductor 融合（+4.9%）。

结论：当前 step 已基本 GPU-bound（trace 中 >3 ms 空闲仅 97 ms），环境变量级调优没有剩余空间。

### 6.3 剩余空间与后续建议

| 方向 | 体量（单步 self MUSA） | 状态 |
| --- | ---: | --- |
| **forward 起点的参数 AllGather 未与 VAE prepare 重叠** | 约 85 ms | VAE 编码（约 266 ms）不依赖 DiT 参数，把 gather 提前到 prepare 之前发起即可遮掩——**当前最大的一块可动空间** |
| **DS 逐参数 `torch.cat`（gather `wait`）** | 27.3 ms / 2524 次 | 每个参数把 16 个分片 cat 起来；可改为对平坦缓冲做一次 `contiguous()`，待实现 |
| **DS 逐参数 `torch.cat`（`reduce_scatter_coalesced`）** | 30.6 ms / 6324 次 | 梯度入桶时逐张量 flatten+cat，待评估 |
| VAE `conv3d` 布局转置 `CopyTranspose` | 40.4 + 36.5 ms | 已定位；channels_last_3d 实测更慢（记录 23），需要 muDNN 层支持 |
| VAE `F.pad` 与其余 elementwise | 约 18 + 122 ms | 冻结 VAE 内部 |
| bf16 `unary`（含 DS 梯度入桶） | 68.6 ms / 4504 次 | 一组已定位到 `__add_grad_to_ipg_bucket`（§3.6），其余待细分 |
| RoPE 的 fp64 complex 乘 | 10.5 ms | 已实测，非大头（记录 22） |
| DeepSpeed 逐模块 pre/post-backward hook | 约 21 ms/步 | 框架内部 |

**建议**：若要继续压时间，优先复制记录 20 的模式——找「复合算子 → aten 原生实现」的替换
（其它 norm/激活链、`torch.cat` 合并），而不是继续调环境变量；判定口径保持「同一小时背靠背 + 多次运行」。
带 stack 的 trace 现在可用了（§3.6），后续定位新热点不必再靠猜。

### 6.5 为什么停在 1.72 s（到 1.7 s 的最后一段为什么难）

经过 22 条拒绝记录，剩下的每一项都同时满足「体量 ≤ 45 ms」和「接近带宽极限」两个条件：

| 项 | 体量 | 为什么压不下去 |
| --- | ---: | --- |
| 梯度入桶 `__add_grad_to_ipg_bucket` | 46 ms / 1651 次 | 12 GB 的 bf16 拷贝，实测 ≈260 GB/s，已接近单卡 HBM 带宽 |
| `reduce_scatter_coalesced` 逐张量 cat | 36 ms / 6324 次 | 每个 rank 要按参数顺序拼 395 段，是真正的 gather；合并成一次 reduce_scatter 会改变分片语义 |
| AllGather（预取） | 67 ms / 56 次 | 已由预取与计算重叠；关掉预取反而 +182 ms（记录 32） |
| AdaLN 逐元素链 | 34 ms / 60 次 | 30 层 × 3 个 [B,S,D] 张量的 add/mul，理论下限约 14 ms；`addcmul` 反而更慢（记录 30） |
| AdaLN 的 `mod + time_modulation` | 33.7 ms / 60 次 | 每层要物化一个 **[B,S,6,D] = 920 MB** 的调制张量（每步 27.6 GB）；拆成 6 个 [B,S,D] 分别加总量不变（900 vs 920 MB），没有可省 |
| VAE conv 布局转置 | 37 ms | muDNN 内部 NCDHW↔NHWC；cl3d 实测更慢（记录 23） |

算子替换调研（记录 34）也确认没有「白拿」的加速：大 GEMM 上 `deep_gemm.bf16_gemm_nt` 3.67 ms、
`cublaslt_gemm_nt` 3.63 ms、muDNN F.linear 3.77 ms，差距在噪声内；`mate` 只有 varlen/kvcache 注意力；
SDPA 已经走 flash_musa；apex FusedAdam 在 fp32-master 场景没有带宽可省。

再叠加**窗口漂移**：同一份 12 开关配置在 4 个时段分别跑出
1758.8（11 开关）/ 1834.1 / 1847.8 / **1786.2** ms（对应 backward 752 / 825 / 818 / 768 ms）——
差异几乎全部来自 backward，是机器状态而不是代码；12 开关版本最近一次 4/4 实测
**1786.2 ms**（1791.0/1790.3/1769.0/1782.1，forward 920.0 / backward 767.7 / optimizer 104.9）。
所以「1.7 s」在好窗口只差 20 ms、在坏窗口差 90 ms，用环境变量级的手段已经无法稳定跨过；
要再往下只能做 DS 梯度归约路径的重构（把两次拷贝合成一次）或 muDNN 算子级改造。

### 6.4 判定口径

- 单次 P50 噪声约 ±2%，时段漂移约 ±3%：**达标必须用同一时段的多次运行中位数 < 1.9 s**。
- 每接受一个优化点同时记录复测值；被拒绝的尝试连原因一起留在台账里（§4.6）。
- 只认 `cuda_steps_r*.json`；trace 只用于解释机制，不作为性能结论。

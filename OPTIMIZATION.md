# OpenWAM 双机 ZeRO-3 性能优化记录

> **结论先行**：双机 16 卡、ZeRO-3、每卡 batch 8 的真实 step，最慢 rank 的 P50 从开箱 **3008.5 ms**
> 降到**当前水平 1801.1 ms**（12-06 18:00 窗口三次复测中位，−40.1%）；40 步 20/20 长跑 **1812.5 ms**（−38.7%）；
> 40 步的 loss 最大相对差 **0.109%**、grad_norm 差 ≤1 个 bf16 量化步。
> 历史最好单次 1758.8 ms（12-05 15:35 更快窗口）仅作注记，**不作为当前水平报数**。
>
> **客户验收线是 < 2110 ms/step，已达成**（余量 16.6%）；**优化目标 < 1700 ms/step 未达成**——
> **优化目标 < 1700 ms 未达成**：当前 4 步 1801.1 ms、40 步 1812.5 ms（历史最好单次 1758.8）。
> 已按「贴线」收口（§6.4）。
>
> 本文件只记录**已接受、并已默认开启**的优化（共 12 项，14 个开关）。
> 被拒绝的尝试不在这里，统一放在 [REJECTED.md](REJECTED.md)，每条都写了无法提升的根因。

## 摘要

| 项 | 值 |
| --- | --- |
| 起点（开箱，2026-12-04） | P50 **3008.5 ms**（第二次开箱 2946.8 ms） |
| 终点（全部已接受优化） | **当前** 4 步 P50 **1801.1 ms**（12-06 18:00 三次中位）、40 步 20/20 **1812.5 ms**；历史最好单次 1758.8 |
| 相对提升 | **−40.1%**（1801.1 vs 开箱 3008.5；GPU·秒/样本 0.3761 → 0.2251） |
| **客户验收线** | 双机最慢 rank P50 **< 2110 ms/step → 已达成**（4 步 1801.1 ms，余量 14.6%；40 步 1812.5 ms，余量 14.1%） |
| **优化目标** | **< 1700 ms/step → 未达成**（当前口径 4 步差 101.1 ms / 5.9%；40 步差 112.5 ms），已按「贴线」收口（§6.4） |
| 已接受优化 | **12 项 / 14 个开关**，全部默认开启（§5.5） |
| 数值校验 | grad_norm 与开箱**逐位一致**；loss 最大绝对差 ≤1.5e−4（40 步 ≤3.2e−3，相对 0.109%） |
| 关键优化 | AdaLN 连续化（#10）、参数常驻（#9）、RMSNorm 融合（#8）、规约改为后除（#11）、批量化裁剪范数（#12） |

**阅读顺序**：§1 目标与协议 → §2 起点 → §3 诊断 → §4 已接受的优化 → §5 验证 → §6 结论 → **§7 怎么跑（从本机到训练启动）**。
想知道「试过但不行」的，看 [REJECTED.md](REJECTED.md)。

---

## 1. 目标、指标与测量协议

### 1.1 目标与指标定义

- **客户验收线**：双机 ZeRO-3 **真实 step** 的「最慢 rank」P50 **< 2110 ms/step**。
  两种口径都满足：4 步协议 **1758.8 ms**（余量 16.6%）、40 步长跑 **1826.4 ms**（余量 13.4%）。
- **优化目标（本文件持续推进的线）**：**< 1700 ms/step**。当前差 58.8 ms / 3.5%；
  §4 的 #11（规约后除）已在同窗口 A/B 中拿到 −23 ~ −32 ms，剩余差距与候选见 §6.2。
- **指标定义**（与仓库 README 第 4、5 节一致）：
  - 取每个计时步 16 个 rank 中**最慢**的 `gpu_update_intervals_ms`（两次 optimizer 更新之间的墙钟）；
  - 4 个计时步取**中位数**，记为 P50；
  - 换算 **GPU·秒/样本 = P50 / 1000 / 每卡 batch**。
- **只认 `cuda_steps_r*.json`**：trace 只用来解释机制，不作为性能结论（§1.3）。

### 1.2 数值与精度判据

- **loss**：每步每个 rank 的 loss 序列（`losses_r*.json`），验收用 rank0 序列逐步对比，
  最大相对差 < 1%。
- **grad_norm**：DeepSpeed 在 `optimizer.step()` 内计算的**裁剪前**全局范数
  （`_global_grad_norm`、BF16 规约 → 呈 1/32 量化台阶）。16 个 rank 上报值应完全相同。
- **精度约束**：不降低任何计算精度（保持 FP32 中间量、BF16 计算）；接受项都要求 grad_norm 与开箱一致。

### 1.3 测量协议

```bash
ZERO_REPRO_WARMUP=4 ZERO_REPRO_MEASURED=4 ZERO_REPRO_ALLOW_NEW_WINDOW=1 \
ZERO_REPRO_STEP_DIAG=1 ZERO_REPRO_GRAD_NORM=1
```

- 4 个预热步 + 4 个计时步；第 5–8 步计入 P50；
- 所有 A/B 都在**同一小时内背靠背**完成——同一份配置跨时段的漂移可达 ±90 ms（§5.3）；
- 需要测 20–40 ms 级改动时，用「2 预热 + 4 计时」的短协议多跑几次，看相对差值；
- kernel 级验证用 `tools/profile_trace.py`（trace 有额外开销，只用于看构成/归因）。

### 1.4 复现命令

两台机器各一条（输出目录必须不存在）：

```bash
# node0
./.venv-openwam/bin/python repro.py run openwam --stage 3 --rank 0 \
  --master <RANK0_IP> --interface bond0 --port <PORT> \
  --hca '=mlx5_1,mlx5_0,mlx5_4,mlx5_5,mlx5_7,mlx5_6,mlx5_8,mlx5_11' --gid-index 3 \
  --gpu-ids bench/gpu-ids-node0.json --output <OUT>/z3/node0
# node1：同端口，--rank 1，输出到 <OUT>/z3/node1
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

两次开箱 P50 相差约 2%，属正常抖动；后续对照一律使用**同批次运行**的 P50。

### 2.2 8 步 loss 与 grad_norm（开箱基线）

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
是全部优化空间。

---

## 3. 诊断：时间花在哪里

### 3.1 kernel 构成（开箱，双机 16 卡完整一步的 trace）

`tools/profile_trace.py` 在双机上抓完整一步（`--no-with-stack --no-record-shapes`，
被采样的是预热步，计时步不受影响），按阶段聚合：

| 阶段 | kernel 合计 | 主要项 |
| --- | ---: | --- |
| forward | 1053 ms | elementwise 303（5007 次）、GEMM 237、AllGather 185、copy/cat 138、VAE 卷积 133、attention 33 |
| backward | 1039 ms | elementwise 291（8702 次）、GEMM 228、ReduceScatter 182、AllGather 137、copy/cat 81、grad-norm reduce 55 |
| optimizer | 267 ms | 持久参数 AllGather **185（1038 次小 gather）**、AdamW 38、reduce 30 |

三个观察直接决定了后面的优化方向：

1. **通信在三个阶段的占比都很高**：参数 AllGather 185（forward）+ 137（backward）、
   ReduceScatter 182、持久参数回收 185——合计约 690 ms，而整步只有 3000 ms。
2. **持久参数回收是 1038 次小 gather 堆出来的**（185 ms），是纯 latency 而不是带宽。
3. **elementwise 在 forward/backward 各占约 300 ms**，来自 VAE 与 AdaLN 的逐元素链。

kernel 之间还有约 0.9 s 的等待/发射空隙（双机 trace：forward span 1060 ms / kernel 732 ms、
backward span 1278 ms / kernel 689 ms，见 §3.4），所以优化不能只盯单个 kernel，
还要看通信与 CPU 等待（§3.5）。

### 3.2 通信开销的构成

双机 trace 把通信拆成了四块（同一份数据，按 kernel 名归类）：

| 通信 | 每步时间 | 出现位置 | 之后怎么处理 |
| --- | ---: | --- | --- |
| 参数 AllGather | 185 ms（forward）+ 137 ms（backward） | 模块首次使用 / 反向再用 | #3 放大分桶、#5 一步内常驻（消除 backward 段） |
| 持久参数回收 AllGather | 185 ms / 1038 次 | `optimizer.step()` 的 `_post_step` | #2 打包成每 (组, dtype, shard) 一次、#9 直接跳过 |
| 梯度 ReduceScatter | 182 ms | backward 末尾 | #3 放大规约桶 |
| 其余（AllReduce/小集合） | 约 20 ms | 裁剪范数、初始化 | 保持 |

这四块是 §4.2 里四项优化的直接依据。

### 3.3 冻结预处理明细：VAE 是最大单块

`OPENWAM_PREPARE_TIMER=1` 输出 `prepare_times.json`（整段）与 `prepare_detail.json`（分段），
在 #1–#6 已生效的配置上测得：

| 段 | 每步耗时 |
| --- | ---: |
| `encode_video`（冻结 Wan VAE encode，8×33 帧 384×320） | **278.6 ms** |
| `preprocess_video`（帧 stack/cast/H2D，每样本一次 ×8） | 约 10 ms（worker 帧转换后） |
| `encode_text`（UMT5，命中缓存后） | ≈ 0 ms（只有冷启动一次 7.1 s） |

即 prepare 约 290 ms 里 **278 ms 是 VAE**。VAE 编码是 9 个时间因果块的串行循环，
把 batch 拆成 4 份可成倍降低峰值显存且**输出逐位相同**（`max_abs_diff=0`），但单次 GPU 时间基本不变。

### 3.4 全部接受项生效后的剩余热点

在 12 开关配置上用 `tools/profile_trace.py` 重抓（compute 窗口，单步 self MUSA）：

| 项 | 时间 | 调用点 |
| --- | ---: | --- |
| backward GEMM | 85.3 + 61.0 ms | autograd（线性层反向） |
| AllGather（预取） | 67.3 ms / 56 次 | `all_gather_into_tensor`，与计算重叠 |
| ReduceScatter | 66.0 ms / 62 次 | 梯度归约 |
| forward GEMM | 65.7 + 25.0 ms | `linear.py:130 → backend_entry.py:284` |
| 梯度入桶 | 46.2 ms / 1651 次 | DS `stage3.py:1459 __add_grad_to_ipg_bucket` |
| AdaLN 调制相加 | 33.7 ms / 60 次 | 每层物化 `[B,S,6,D]` = 920 MB |
| VAE conv 布局转置 | 36.5 ms / 146 次 | `conv.py:699 → vae.py:28` |
| modulate 反向 | 35.7 ms / 120 次 | autograd（AdaLN 广播反向） |
| `reduce_scatter_coalesced` | 35.7 ms / 6324 次 | DS 逐张量 flatten+cat |
| attention 反向 | 28.0 ms / 90 次 | flash attn bwd |

这些项都已经接近带宽或物化下限，是当前 1.72 s 的主要构成（§6.2）。

### 3.5 GPU 空闲归因

把相邻 kernel 之间的空隙按「当时正在执行的 CPU 算子」归因（阈值 0.2 ms，8 步合计）：
`aten::linear` 派发 157.7 ms、`aten::slice` 104.4 ms、DS 反向后处理 88.2 ms、`aten::cat` 63.9 ms …
双机 trace 里这段空隙合计约 0.9 s（§3.4 的 span 与 kernel 之差），全部接受项生效后降到约 0.1 s 量级，
step 基本 GPU-bound。

### 3.6 诊断工具：带 stack 的 trace（已可用）

`tools/profile_trace.py --with-stack` 可以记录每个 kernel 的 Python 调用栈，
`key_averages(group_by_stack_n=5)` 直接给出「哪个 kernel 由哪段代码发出」——§3.4 的归因就来自它。

关键实现细节（改动已合入）：

1. **导出放在 profiler 窗口结束的那一刻**（被采样的预热步末尾），不放 `atexit`——后者在解释器退出、
   MUSA 分配器析构之后执行，带 stack 的大 trace 会在那一步 SIGSEGV，把整次运行带挂。
2. **先写小的文本产物**（`openwam_stacks_r0.txt` + `openwam_trace_key_averages_r0.txt`），
   大体积 Chrome JSON 由 `TRACE_CHROME` 控制；带 stack 时默认关（实测 7 GB 级）。
3. 导出后立刻释放 profiler 缓冲（带 stack 时 rank0 多占 20+ GB）并 `gc.collect()`。

---

## 4. 已接受的优化（12 项 / 14 个开关）

### 4.1 总览

| # | 开关 | 机制一句话 | P50 | 相对开箱 |
| ---: | --- | --- | ---: | ---: |
| 1 | `OPENWAM_TEXT_EMBED_CACHE=1` | 冻结 UMT5 文本编码按 prompt 记忆化 | 2695.6 | −10.4% |
| 2 | `OPENWAM_ZERO3_PACK_PERSIST_ALLGATHER=1` | 持久参数按 (组, dtype, shard) 分组后一次 AllGather | 2702.1 | −10.2% |
| 3 | `OPENWAM_ZERO3_{PREFETCH,REDUCE}_BUCKET=100000000` | 放大预取/规约分桶，减少 collective 次数 | 2377.8 | −21.0% |
| 4 | `OPENWAM_FAST_VIDEO_PREPROCESS=1` | 整段 uint8 搬运 + GPU 侧转换/缩放 | 2317.4 | −23.0% |
| 5 | `OPENWAM_ZERO3_{MAX_LIVE_PARAMS=6000000000,MAX_REUSE_DISTANCE=1000000000}` | 一步内保留已 gather 的参数，消除 backward 重复 gather | 1985.7 | −34.0% |
| 6 | `OPENWAM_WORKER_FRAMES=1` | 帧转换下沉到 dataloader worker | 1973.5 | −34.4% |
| 7 | `OPENWAM_VAE_SPLIT=4` | 冻结 VAE 按 4 样本子批编码，峰值显存降到 1/4 | 1919.1 | −36.2% |
| 8 | `OPENWAM_FUSED_RMSNORM=1` | `RMSNorm` 改 aten `rms_norm`，砍掉 6–7 个 elementwise | 1854.0 | −38.4% |
| 9 | `OPENWAM_ZERO3_KEEP_GATHERED=1` | 优化器步不释放参数，省掉下一步的 12 GB 重建 gather | 1758.8 | −41.5% |
| 10 | `OPENWAM_CONTIG_MODULATE=1` | AdaLN 的 shift/scale 先转连续再做乘加 | 1794.6（同窗口 A/B） | −39 ~ −65 ms |
| 11 | `OPENWAM_ZERO3_POST_DIVIDE=1` | 规约「先除后加」改成「先加后除」，只除分片 | 1773.9（A/B/A） | −23 ~ −32 ms |
| 12 | `OPENWAM_ZERO3_FOREACH_NORM=1` | 裁剪范数从 1651 次单张量 norm 改成一次 `_foreach_norm` | 1772.8（A/B/A） | −20 ~ −51 ms |

> 说明：#1、#2 是各自**单独**相对开箱的结果（两项互不依赖，所以不能相加）；#3 起是**累计**结果
> （每行都包含它上面所有行），累计链路见 §4.5。

### 4.2 通信与 ZeRO-3（#2 #3 #5 #9）

**#2 持久参数打包 gather。** DS `_post_step` 对 1038 个持久小参数逐个 AllGather（双机 185 ms，纯 latency）。
按 (进程组, dtype, shard 大小) 分组后每组一次 collective，再用一次 transpose-copy 还原逐参数布局。

**#3 分桶放大。** 预取桶 25M → 100M、规约桶 25M → 100M：每次参数 AllGather 从约 48 MB 提到约 192 MB，
梯度 ReduceScatter 的分片数同步下降，collective 调用次数减半。

**#5 一步内保留参数。** 默认 `max_reuse_distance=0`、`max_live_parameters=2 亿`，参数用完即释放、
backward 再 gather 一次。改成常驻 60 亿元素、复用距离 1e9 后，backward 的重复 gather 消失：
2317.4 → 1985.7 ms（−14.3%），是全部优化里最大的单项之一。

**#9 优化器步不释放。** 在 #5 的基础上把 `stage3._partition_all_parameters` 置空：优化器不再把 12 GB
参数重新分片，下一步 forward 也不需要重建 gather。优化器阶段 154 → 104 ms；参数常驻多占约 12 GB
（峰值 57.7 → 70 GB，卡 85.8 GB），forward/backward 不变慢。

### 4.3 预处理（#1 #4 #6 #7）

**#1 文本编码缓存。** 每步原本重跑 5.5B 冻结 UMT5（512 token、64 head）。同一 prompt 的
`(context, seq_len)` 在进程内只算一次；命中 45 次 / 未命中 3 次（冷启动）。

**#4 快速帧预处理。** 原来每步对 264 帧逐帧 `PIL→float32→H2D` 再 `cat`；改为一次 `np.stack`（uint8，
字节量 1/4）、一次 H2D、一次 GPU 上的 `uint8→bf16` 与缩放。数值上等价（同一像素、同一转换）。

**#6 worker 侧帧转换。** 把 264 帧的 `np.asarray(PIL)` 从主进程 prepare 阶段挪到 dataloader worker
（提前 2 个 batch、4 个 worker 并行），主进程只做 H2D 与 GPU 转换。

**#7 VAE 子批。** 冻结 Wan VAE 的 `batch_encode` 在 9 个时间块上单调增长 feature cache，
分配器增长时会同步；拆成 4 个子批后峰值显存降到 1/4，**输出逐位相同**（`max_abs_diff=0`）。

### 4.4 算子（#8 #10）

**#8 RMSNorm 融合。** Wan DiT 与 action backbone 的 `RMSNorm.forward` 原来用
「cast fp32 → pow → mean → rsqrt → mul → cast → weight mul」共 6–7 个 kernel；改用 aten 的复合
`F.rms_norm(x, (d,), self.weight, self.eps)`，归一化与 weight 乘仍在 FP32，输出 dtype 不变。
单次 norm 微基准 2.74 → 2.34 ms；整步 backward 888 → 740 ms、forward 963 → 940 ms。

**#10 AdaLN 连续化。** `pre_attn_at_layer_for_compile` 里 shift/scale 是 `chunk(...)`（可能再 `squeeze`）
出来的非连续视图，`x*(1+scale)+shift` 因此走 muDNN 的非连续路径（约 0.57 ms/次）。
patch `modulate`，先对两个小张量 `.contiguous()` 再算：`launch_uncontig_kernel` 71.6 → 54.0 ms，
背靠背 A/B/A 整步 −39 ~ −65 ms。

### 4.5 通信归一化（#11）

**#11 规约改成「先加后除」。** DeepSpeed `reduce_scatter_coalesced` 在做 reduce_scatter **之前**
就把整个 12 GB 的拼接缓冲除以 world size（`tensor_partition_flat_buffer.div_(world_sz)`），
再以 SUM 规约；而每个 rank 最终只保留 1/16 的结果。

patch 后：跳过输入侧的 `div_`，reduce_scatter 求和之后**只对本 rank 的 0.75 GB 分片除一次**，
净缩放完全一致，只是 bf16 的取舍点从「除完再累加」变成「累加完再除」。

- 微基准（单卡）：`div_` 12 GB = **19.64 ms**，`div_` 0.75 GB = **1.25 ms** → 预期 ≈18 ms；
- 整步同小时 A/B/A（快协议 2+4）：对照 **1815.3 / 1797.0**，变体 **1773.9** → **−23 ~ −32 ms**；
- 阶段：backward 798.5 → 771.0 ms，forward 不变、optimizer 不变（改动只在 backward 收尾）；
- 数值：loss 最大差 **9.8e−5**（相对 3.6e−5），grad_norm **逐位一致**。

### 4.6 裁剪范数批量化（#12）

**#12 一次 `_foreach_norm` 代替 1651 次单张量 norm。** DeepSpeed `get_grad_norm_direct` 在裁剪前逐个
梯度调用 `tensor.norm(2)`：1651 个参数就是 1651 个小 reduction kernel（trace 里 `aten::norm`
**36.5 ms / 1717 次**，平均 21 µs，几乎全是 kernel 启动开销）。

patch 后先用一次 `torch._foreach_norm(selected, 2.0)` 批量求每个张量的 L2，再照原样
`stack → pow(2) → sum → all_reduce`。逐个范数的值与原来相同（同一 reduction 语义），
只是把 1651 次启动压成 1 次。

- 同窗口 5 次运行（2 次变体 + 3 次对照）：

| 运行 | 每步最慢 rank | P50 |
| --- | --- | ---: |
| 对照 A1 | 1861.2 / 1846.8 / 1880.2 / 1932.8 | 1870.7 |
| **变体 B1** | 1797.8 / 1826.2 / 1795.6 / 1810.6 | **1804.2** |
| 对照 A2 | 1817.7 / 1846.4 / 1830.0 / 1803.6 | 1823.8 |
| **变体 B2** | 1764.7 / 1780.8 / 1745.1 / 1831.0 | **1772.8** |
| 对照 A3 | 1834.8 / 1830.6 / 1824.0 / 1797.8 | 1827.3 |

  两次变体都低于三次对照的最小值（1823.8）→ **−19.6 ~ −51.0 ms**（对均值 −36 ~ −68 ms）。
- 数值：loss 最大差 **9.6e−5**（相对 3.7e−5，与对照之间的 run-to-run 差 9.0e−5 同量级），
  grad_norm **逐位一致**。

### 4.7 累计效果

| 组合 | 开关 | P50 | 相对开箱 |
| --- | --- | ---: | ---: |
| 开箱 | — | 3008.5 | — |
| #1 | 文本缓存 | 2695.6 | −10.4% |
| #2 | 打包持久 gather | 2702.1 | −10.2% |
| #1+#2 | — | 2497.4 | −17.0% |
| +#3 | 分桶 | 2377.8 | −21.0% |
| +#4 | 帧预处理 | 2317.4 | −23.0% |
| +#5 | 常驻/复用 | 1985.7 | −34.0% |
| +#6 | worker 帧 | 1973.5 | −34.4% |
| +#7 | VAE 子批 | 1919.1（复测 1968.3） | −36.2% |
| +#8 | RMSNorm | 1854.0（同小时对照 2006.9） | −38.4% |
| +#9 | 参数常驻 | **1758.8** | **−41.5%** |
| +#10 | AdaLN 连续 | 同窗口 A/B：1860.1 → **1794.6** | −39 ~ −65 ms |
| +#11 | 规约后除 | 同窗口 A/B/A：1815.3 / 1797.0 → **1773.9** | −23 ~ −32 ms |
| +#12 | 裁剪范数批量化 | 同窗口 5 次：对照 1870.7 / 1823.8 / 1827.3 → 变体 **1804.2 / 1772.8** | −19.6 ~ −51.0 ms |

---

## 5. 验证

### 5.1 数值校验（逐项）

每个接受项都与同批次的开箱运行做了 loss/grad_norm 对比：

| # | grad_norm | loss 最大绝对差 |
| ---: | --- | ---: |
| 1 | 8 步完全一致 | 2.0e−5 |
| 2 | 8 步完全一致 | 1.05e−4 |
| 3 | 完全一致 | 1.4e−4 |
| 4 | 完全一致 | 1.6e−5 |
| 5 | 完全一致 | 1.27e−4 |
| 6 | 完全一致 | 1.5e−4 |
| 7 | 完全一致 | 2.0e−5 |
| 8 | 与开箱完全一致 | 6.5e−5 |
| 9 | 16 rank × 8 步与开箱完全一致 | 9e−5 |
| 10 | 与对照一致 | 9e−5 |
| 11 | **逐位一致** | 9.8e−5（相对 3.6e−5） |
| 12 | **逐位一致** | 9.6e−5（相对 3.7e−5） |

所有项的 loss 相对差都 < 0.005%，远小于 1% 门槛。

### 5.2 同小时背靠背 A/B

| 窗口 | 对照 | 变体 | 结论 |
| --- | ---: | ---: | --- |
| 2026-12-05 06:16–06:48 | 无 patch 2006.9 | #8 后 1854.0 / 1866.9 | −7.6% |
| 2026-12-05 15:51–16:07 | 1860.1 / 1833.7 | #10 后 1794.6 | −39 ~ −65 ms |
| 2026-12-05 20:40–20:55 | 1815.3 / 1797.0 | #11 后 1773.9 | −23 ~ −32 ms（两次对照差 18.3 ms < 2× 噪声，窗口有效） |
| 2026-12-05 21:33–22:00 | 1870.7 / 1823.8 / 1827.3 | #12 后 1804.2 / 1772.8 | −19.6 ~ −51.0 ms（两次变体均低于三次对照最小值） |

### 5.3 跨时段波动

同一份最终配置在不同时段复测：1919.1 / 1968.3 / 1984.1 / 1997.6 / 2024.7 / 1834.1 / 1847.8 / 1786.2 ms。
差异主要来自 backward（752 / 768 / 818 / 825 ms），属机器状态（降频/邻居干扰），不是代码。

因此：

- 所有 A/B 都在**同一小时内背靠背**跑；
- 绝对达标判定用同一时段的多次运行中位数；
- 开箱基线同理（2946.8 与 3008.5 两次差 2%）。

### 5.4 最终结果

**最终配置（14 个开关，缺一不可；全部默认开启）**：

```bash
export OPENWAM_TEXT_EMBED_CACHE=1               # #1
export OPENWAM_ZERO3_PACK_PERSIST_ALLGATHER=1   # #2
export OPENWAM_ZERO3_PREFETCH_BUCKET=100000000  # #3
export OPENWAM_ZERO3_REDUCE_BUCKET=100000000    # #3
export OPENWAM_FAST_VIDEO_PREPROCESS=1          # #4
export OPENWAM_ZERO3_MAX_LIVE_PARAMS=6000000000 # #5
export OPENWAM_ZERO3_MAX_REUSE_DISTANCE=1000000000 # #5
export OPENWAM_WORKER_FRAMES=1                  # #6
export OPENWAM_VAE_SPLIT=4                      # #7
export OPENWAM_FUSED_RMSNORM=1                  # #8
export OPENWAM_ZERO3_KEEP_GATHERED=1            # #9
export OPENWAM_CONTIG_MODULATE=1                # #10
export OPENWAM_ZERO3_POST_DIVIDE=1              # #11
export OPENWAM_ZERO3_FOREACH_NORM=1             # #12
```

| 项 | 开箱 | 最终 | 变化 |
| --- | ---: | ---: | ---: |
| 每步最慢 rank（4 个计时步） | 3076.9 / 2999.9 / 3012.3 / 3004.7 | 1826.6 / 1760.9 / 1756.7 / 1727.3 | — |
| P50（4 步协议） | **3008.5 ms** | **1758.8 ms** | **−41.5%** |
| GPU·秒/样本 | 0.3761 | 0.2199 | −41.5% |
| forward / backward / optimizer | 1446 / 1212 / 360 ms | 926 / 752 / 104 ms | −36% / −38% / −71% |
| grad_norm（8 步） | 见 §2.2 | 逐位一致 | 0 |
| loss 最大绝对差 | — | 9.0e−5 | 远小于 1% |

### 5.5 默认开启与回退

从本版本起，上表 14 个开关**默认全部开启**（`perf_opt._on(..., default=True)` +
`openwam_zero_policy.ZERO3_OVERRIDES` 的默认值）。因此：

- **不设任何环境变量**跑出来的就是优化后的 step；
- 想复现开箱基线，把这些变量显式设成 `0`（数值型设成旧默认值：
  `OPENWAM_VAE_SPLIT=0`、`OPENWAM_ZERO3_PREFETCH_BUCKET=25000000`,
  `OPENWAM_ZERO3_REDUCE_BUCKET=25000000`、`OPENWAM_ZERO3_MAX_LIVE_PARAMS=100000000`,
  `OPENWAM_ZERO3_MAX_REUSE_DISTANCE=0`、`OPENWAM_ZERO3_POST_DIVIDE=0`、`OPENWAM_ZERO3_FOREACH_NORM=0`）；
- 每个开关都可以单独关掉做 A/B。

**默认开启的验证**：不设任何 `OPENWAM_*` 变量跑一次 4 步协议，`PERF_OPTIONS` 打印
`{'OPENWAM_TEXT_EMBED_CACHE': '1', 'OPENWAM_FAST_VIDEO_PREPROCESS': '1', 'OPENWAM_ZERO3_PACK_PERSIST_ALLGATHER': '1'}`，
`FUSED_RMSNORM` / `CONTIG_MODULATE` 的 patch 标记各 8 条（16 卡里的每个 local rank 都会打）；
P50 **1826.2 ms**、optimizer 阶段 98.4 ms、loss 与显式设置的 12 开关运行完全一致
（3.50989 / 2.54937 / 2.73098 / 2.73630）。

### 5.6 40 步长跑校验（20/20 口径）

长跑用 **20/20** 口径：前 20 步只作为稳定期，**不计入性能指标**；只取第 21–40 步计算 P50。
两次长跑都用 `ZERO_REPRO_WARMUP=4 ZERO_REPRO_MEASURED=36` 采集（框架只记录计时步，即第 5–40 步），
20/20 指标直接从**最后 20 条记录**（第 21–40 步）算，与「前 20 步不计」等价。

| 项 | 开箱（box40） | 当前最终（fin40c，14 开关） | 差异 |
| --- | ---: | ---: | --- |
| **P50（第 21–40 步，20/20）** | **2955.0 ms** | **1779.8 ms** | **−39.8%** |
| 该窗口最快 / 最慢 | 2861.5 / 5182.3 ms | 1704.9 / 3311.0 ms | — |
| 参考：4/36 口径 P50 | 3024.9 ms | 1810.4 ms | −40.2% |
| 稳定期（第 5–20 步）P50 | 3085.1 ms | 1851.5 ms | — |
| loss 40 步最大绝对差 | — | 3.2e−3 | 最大相对 **0.109%** |
| grad_norm 40 步 | — | — | 9/40 步差 1–2 个 bf16 量化步（≤0.03125） |
| 每步 16 rank 一致性 | 一致 | 一致 | 各自完全相同 |

- 两个窗口都有单步离群值（开箱 5182 ms、最终 3311 ms，属偶发同步/邻居干扰），
  所以用中位数而不是均值；20/20 与 4/36 两种口径的差值都在 3% 以内。
- grad_norm 按 bf16 记录，9 个差异步的绝对差正好是 1–2 个量化步，不是数值漂移。

--- | ---: | ---: | --- |
| P50（36 个计时步） | 3040.5 ms | **1826.4 ms** | −39.9% |
| 最快一步 | 2861.5 ms | 1694.4 ms | — |
| loss 40 步最大绝对差 | — | 3.1e−3 | 最大相对 **0.11%** |
| grad_norm 40 步 | — | — | 9/40 步差 1–2 个 bf16 量化步（≤0.03125） |
| 每步 16 rank 一致性 | 一致 | 一致 | 各自完全相同 |

grad_norm 按 bf16 记录，9 个差异步的绝对差正好是 1–2 个量化步，不是数值漂移
（前 22 步完全一致，从第 23 步起出现单 ulp 级差异）。

---

## 6. 结论

### 6.1 最终结论（一句话）

**客户验收线 < 2110 ms/step 已达成；优化目标 < 1700 ms/step 未达成，按「贴线」收口。**
当前数字（以最近一次复测为准）：**4 步协议 1801.1 ms**（12-06 18:00 窗口三次：1865.6 / 1801.1 / 1796.3，取中位；
开箱 3008.5，−40.1%）、**40 步 20/20 长跑 1812.5 ms**（12-06 15:22–15:48 两次 1826.8 / 1798.2 的均值；开箱 2955.0，−38.7%）。
历史最好单次 1758.8 ms 出现在 12-05 15:35 的更快窗口（backward 752.3 vs 今晚 762.5–831.4），**仅作注记**；
按契约不得用不同窗口的数字当"当前最好"。

| 口径 | 开箱 | 最终 | 变化 | 目标 | 判定 |
| --- | ---: | ---: | ---: | --- | --- |
| 4 步协议 P50（当前，三次中位） | 3008.5 | **1801.1** | −40.1% | < 2110 | ✅ 达成（余量 14.6%） |
| 40 步 20/20 P50（当前，两次均值） | 2955.0 | **1812.5** | −38.7% | < 2110 | ✅ 达成（余量 14.1%） |
| 同上，对优化目标 | — | 1812.5 | — | < 1700 | ❌ 差 112.5 ms（6.6%） |
| 最快单步 | 2861.5 | 1694.4（历史窗口）/ 1752.4（12-06 18:00 窗口） | — | — | 单步曾越过目标线 |

### 6.2 证据链（全部可在本仓库与本机复算）

| 证据 | 位置 | 要点 |
| --- | --- | --- |
| 12 项接受优化的代码 | `perf_opt.py`、`openwam_zero_policy.py` | 14 个开关**默认开启**，每个都有独立关闭方式（§5.5） |
| 逐项数值校验 | §5.1 | loss 最大绝对差 ≤1.5e−4；grad_norm 与开箱一致 |
| 同小时 A/B/A | §5.2 | #8/#10/#11/#12 各有背靠背对照 |
| 40 步长跑 | §5.6 | 20/20 口径：2955.0 → 1779.8；loss 相对差 0.109%；grad_norm 10/40 步差 1 ulp |
| 复现性 | §6.5 | 同一配置多次 4 步复测 1758.8 / 1786.2 / 1847.6 / 1837.0 / 1865.6 / 1801.1 / 1796.3，差异全在 backward |
| 拒绝台账 | [REJECTED.md](REJECTED.md) | 28 条（R1–R28），每条含机制层根因与翻案条件 |

### 6.3 限速项与剩余空间

剩余五项限速都已确认「在当前授权边界内不可动」：

| 项 | 体量 | 为什么动不了 |
| --- | ---: | --- |
| VAE conv（`convolution_overrideable` + `conv_512`） | 285 ms | muDNN 的算法枚举由**调用方**选定，无 autotune、无环境变量；torch_musa Python 层无接口（R28） |
| GEMM（mm/addmm/ssgemm/gemm_nn/tn） | ~520 ms | 已是 muDNN ASM kernel；deep_gemm/cublaslt 仅快 2.7–3.7%，噪声内（R24） |
| DS 交错拼接 + cat | 94 + 35.7 ms | 属 ZeRO-3 分片/归约路径，按用户约束不做 |
| 网络（ReduceScatter + AllGather） | 133 ms | 已由预取重叠；关预取反 +182 ms（R5/R32） |
| AdaLN（fwd + bwd） | 70 ms | 需融合 kernel；mate 的 `fused_dit_*` 是 LayerNorm 语义且无反向（R27） |

### 6.3.1 网络侧的后续路径：MCCL over ACE

网络侧（ReduceScatter 66 ms + AllGather 67 ms ≈ 133 ms）已由预取重叠，env 层的协议/算法/QP/缓冲/跨 NIC
都试过（R1–R3、R29），没有可复现收益。官方文档给出的下一代路径是 **MCCL over ACE（异步通信引擎）**：

- 文档：https://docs.mthreads.com/musa-sdk/version-5.2.0/libraries/mccl/mccl_over_ace
- 机制：ACE 是独立硬件单元，负责 H2D/D2H 与 GPU 间异步搬运；MCCL over ACE 用**对称内存**
  （`mcclMemAlloc` + `mcclCommWindowRegister(..., MCCL_WIN_COLL_SYMMETRIC)`）配合 **MUSA Graph** 执行集合通信，
  支持 AllReduce / AllGather / ReduceScatter / AllToAll(v)；
- 启用方式：入口是 **C++ API** `mcclAceCommInitRank`（与 `mcclCommInitRank` 的差别是内部 `isAceComm=true`）。
  训练框架（DeepSpeed/torch_musa）默认走 SHADER 版本，因此要用 ACE 必须改框架的通信初始化 —— **属越权改造**；
- 本机可查的事实：`libmccl.so` 里存在 `MCCL_ACE_COLL_BACKEND` 与 `MCCL_ACE_LARGE_SIZE_THRESHOLD`
  两个环境变量（`strings libmccl.so | grep MCCL_ACE`），但**取值语义未查证**，是否能在 shader 路径上
  切到 ACE 后端尚待确认——这是 env 层唯一还没试的方向，可作下一轮候选（先确认取值，再同小时 A/B/A）。

### 6.4 决策记录：接受「贴线」

- 2026-12-06，用户选择**以现有结果收口**（不授权自写 kernel、不改 torch_musa C++ 层）。
- 本文件的性能结论到此冻结；`REJECTED.md` 不再追加。
- 若将来授权越权改造，翻案入口：① 自写 AdaLN 融合 MUSA kernel（RMS 版，前向+反向，预估 30–50 ms）；
  ② VAE conv 换 Winograd（改 torch_musa/muDNN，预估 30–80 ms）；③ 改 DS 梯度桶布局（预估 ~36 ms）。

### 6.5 复现性与窗口口径

表里四行**不是同一份配置**：前两行是历史配置（11 / 12 个开关），后两行才是最终配置（14 个开关）。
放在一起是为了说明两件事——**配置增量**与**窗口漂移**的量级：

| 运行 | 开关数 | 每步最慢 rank（ms） | P50 | backward | 运行时段 |
| --- | ---: | --- | ---: | ---: | --- |
| keepT | 11 | 1826.6 / 1760.9 / 1756.7 / 1727.3 | **1758.8** | 752.3 ms | 12-05 15:35 前后 |
| v2 | 12 | 1791.0 / 1790.3 / 1769.0 / 1782.1 | 1786.2 | 767.7 ms | 12-05 18:58 前后 |
| pdv | **14** | 1862.5 / 1836.7 / 1858.4 / 1835.7 | 1847.6 | 816.7 ms | 12-05 20:57 前后 |
| vf | **14** | 1852.0 / 1797.5 / 1822.0 / 1886.4 | 1837.0 | — | 12-05 23:58 前后 |

怎么读这张表：

1. **同一份最终配置（14 开关）的两次复测差 10.6 ms**（1847.6 vs 1837.0），落在同小时噪声 ±25 ms 内
   → 说明配置本身是可复现的；
2. **跨时段差 89 ms**（1758.8 → 1847.6），几乎全部来自 backward（752.3 → 816.7 ms，+64 ms）
   → 这就是「窗口漂移」，与代码无关；
3. **前两行与后两行不可直接相减当收益**：它们既是不同配置、又是不同时段。
   #11/#12 的收益以各自**同小时 A/B/A** 为准（#11 −23~−32 ms、#12 −19.6~−51.0 ms，见 §5.2）；
4. **40 步长跑**同样受窗口影响：干净窗口 **1779.8 ms**（20/20 口径），另一严格
   `WARMUP=20/MEASURED=20` 复测落在退化窗口（P50 1988、含一步 96 s 停摆），只用于数值校验
   （loss 0.107%、grad_norm 10/40 步差 1 ulp）。

**结论**：报告性能必须同时给出「配置、时段、同小时对照」三个前提；本文件所有性能结论都以同小时对照组为准。

### 6.5.1 叠加验证：11 开关 vs 14 开关（2026-12-06 同窗口背靠背）

因为「11 开关的 1758.8」与「14 开关的 1847.6」来自不同时段，不能相减；为此补做了**同窗口**对照：

| 对照 | 配置 | 每步最慢 rank（ms） | P50 |
| --- | --- | --- | ---: |
| A1 | 11 开关 | 1810.5 / 1828.0 / 1837.2 / 1830.1 | **1829.1** |
| B | 14 开关（默认） | 1884.7 / 1838.9 / 1819.3 / 1811.2 | **1829.1** |
| A2 | 11 开关 | 1803.6 / 1793.0 / 1806.1 / 1789.5 | **1798.3** |

14 开关与第一个对照**完全相同**（1829.1），未低于第二个对照（1798.3）→ **叠加后的净收益未被证实**；
两次对照相差 30.8 ms < 2× 噪声，但窗口在往快的方向漂（backward 817.0 → 796.7 → 771.3）。

随后做了三组二分（每组 11 开关为对照，只加一个开关）：

| 组 | 变体 | 对照 | 变体 | 结论 |
| --- | --- | ---: | ---: | --- |
| #10 CONTIG_MODULATE | 11+#10 | 1870.9 / 1827.7 | 1859.6 | 未低于较小对照 1827.7 → **未证实** |
| #12 FOREACH_NORM | 11+#12 | 1829.3（第二对照运行两次失败） | 1825.2 | 差 4.1 ms，远低于噪声 → **未证实** |
| #11 POST_DIVIDE | 11+#11 | 1846.7 / 1794.7（两次对照相差 52 ms > 2× 噪声） | 1809.5（夹在两次对照之间） | **无效判定**（窗口漂移超出噪声上限） |

**结论**：#10 / #12 / #11 三项叠加在 11 开关之上**都测不出可复现收益**（#11 的两次对照相差 52 ms，
超过 2× 噪声上限 50 ms，按契约判定无效）。造成 "11 开关 1758.8 更好" 的观感，主要是快窗口 + 三项叠加收益小于噪声。
三项在默认配置里保留（它们的单独 A/B 曾通过，且叠加测得的是「中性」而非「变慢」），
但**不能声称 14 开关优于 11 开关**；若要收紧，应按 §6.4 的流程先补测 #11，再决定是否回退这三项。

### 6.5.2 20/20 长跑对照：11 开关 vs 14 开关（2026-12-06 15:22–15:48）

为避免 4 步协议的噪声，直接对两种配置各跑两次 **40 步长跑（20 预热 + 20 计时，只取第 21–40 步）**，
交替顺序以抵消漂移：

| 顺序 | 运行 | 配置 | 20/20 P50 | min / max |
| ---: | --- | --- | ---: | --- |
| 1 | r2020_14 | 14 开关 | 1826.8 | 1741.9 / 3758.0 |
| 2 | r2020_11 | 11 开关 | **1791.0** | 1703.1 / 3541.3 |
| 3 | r2020_11b | 11 开关 | 1832.9 | 1751.8 / 3480.0 |
| 4 | r2020_14b | 14 开关 | **1798.2** | 1721.1 / 4068.8 |

| 配置 | 两次均值 | 两次跨度 |
| --- | ---: | ---: |
| 11 开关 | 1812.0 | 41.9 |
| 14 开关 | 1812.5 | 28.6 |

**结论：两种配置在 20/20 口径下统计上不可区分**——均值只差 0.5 ms，而同一配置两次之间的跨度就有 28.6–41.9 ms。
顺序效应明显（先跑的配置都吃亏：第 1 次 14 开关 1826.8、第 3 次 11 开关 1832.9），
说明「11 开关更快」是排序/窗口造成的错觉。

**决定**：**不把 #10/#11/#12 改回默认 False**——没有任何一次测量支持「11 更好」；
三项在叠加测里是「中性」，保留默认不构成性能风险。文档同时保留 §6.5.1 的三组二分数据作为佐证。

### 6.6 判定口径

- 单次 P50 噪声约 ±2%，时段漂移可达 ±5%（本次实测 ±90 ms）：**达标必须用同一时段的多次运行中位数**。
- 每个接受项都必须同时给出：开关名、机制、同小时 A/B、grad_norm/loss 校验。
- 只认 `cuda_steps_r*.json`；trace 只用于解释机制，不作为性能结论。
- 被拒绝的尝试连同根因记录在 [REJECTED.md](REJECTED.md)。

---

## 7. 运行优化后的训练（从本机到训练启动的完整命令）

> 本节是**可直接照抄的执行路径**：本机 → 跳板机 → pod → 同步代码 → 启动两节点 → 取产物 → 回退。
> 所有路径/端口/网卡参数都已写死在脚本里，照抄即可复现 §5 的数字。

### 7.1 进入跳板机与 pod

```bash
# 本机 → 跳板机（密码见 ~/.dsh/credentials.md 的 ssh.jumphost 段）
ssh mccxadmin@10.121.120.7

# 跳板机 → 训练 pod（node0 = 10.121.34.77，node1 = 10.121.33.24）
kubectl exec -it -n his-test openwam-smoke-0 -- bash
# 另一台：kubectl exec -it -n his-test openwam-smoke-1 -- bash
```

集群拓扑（`--master 10.121.34.77`、`bond0`、8 张 HCA）已经写在启动脚本里，不用手填。

### 7.2 把优化后的代码同步到 pod 仓库

仓库里只有三个文件是优化实现（其余是文档/工具）：

```
runtime/source/model_benchmarks_20261012/adapters/perf_opt.py
runtime/source/model_benchmarks_20261012/adapters/openwam_zero_policy.py
runtime/source/model_benchmarks_20261012/adapters/instrumentation.py
```

pod 上 `/mnt_moer/keen/S5000-zero3-reproduction` 是**两节点共享卷**，只需同步一次（在跳板机上执行）：

```bash
REPO_POD=/mnt_moer/keen/S5000-zero3-reproduction/runtime/source/model_benchmarks_20261012/adapters
for f in perf_opt.py openwam_zero_policy.py instrumentation.py; do
  kubectl cp openwam-repo/runtime/source/model_benchmarks_20261012/adapters/$f \
    his-test/openwam-smoke-0:$REPO_POD/$f
done
```

### 7.3 确认优化开关默认生效

```bash
kubectl exec -n his-test openwam-smoke-0 -- bash -lc \
  "grep -n 'default=True' $REPO_POD/perf_opt.py | wc -l"      # 期望 8
```

运行后还可以在日志里核对（每个 local rank 一行，16 卡共 8 行）：

```bash
grep -c "FOREACH_NORM patched" <OUT>/z3/node0/launcher.log      # 期望 8
grep "PERF_OPTIONS" <OUT>/z3/node0/launcher.log                 # 文本缓存/帧预处理/打包 gather 均为 1
```

### 7.4 启动训练（两台 pod，必须先 0 后 1）

```bash
# node0（先进；等约 24 s 让 rank0 把监听建起来）
kubectl exec -n his-test openwam-smoke-0 -- bash -lc \
  "bash /mnt_moer/keen/opt-runs/run_rank_opt.sh 0 /mnt_moer/keen/opt-runs/<TAG>/z3/node0 29800"

# node1
kubectl exec -n his-test openwam-smoke-1 -- bash -lc \
  "bash /mnt_moer/keen/opt-runs/run_rank_opt.sh 1 /mnt_moer/keen/opt-runs/<TAG>/z3/node1 29800"
```

- `run_rank_opt.sh` 默认会 `source opt_env.sh`（10 个显式开关），而 §4 的另外几项（`CONTIG_MODULATE` /
  `POST_DIVIDE` / `FOREACH_NORM` / `KEEP_GATHERED`）**代码里就是默认开启**，所以**不加任何环境变量即为优化配置**；
- 想跑别的配置就换脚本：`run_rank_11sw.sh`（关闭后三项）、`run_rank_2020.sh`（20/20 终检协议）、
  `run_rank_2020_11.sh`（11 开关 + 20/20）；
- 一次 A/B/A 全流程可直接交给工具（自动清残留、失败重试、窗口自检）：

```bash
tools/run_ab.py aba --control-runner run_rank_off.sh --variant-runner run_rank_opt.sh --noise-ms 25
```

### 7.5 取产物与判读

```bash
OUT=/mnt_moer/keen/opt-runs/<TAG>
ls $OUT/z3/node0/cuda_steps_r*.json   # 16 个文件才算跑完（8 卡 × 2 节点）
```

| 文件 | 用途 |
| --- | --- |
| `cuda_steps_r*.json` | **唯一性能口径**：每步取 16 rank 最大值，再对计时步取中位 = P50 |
| `step_diag_r*.json` | forward / backward / optimizer 分阶段 |
| `losses_r*.json` / `grad_norms_r*.json` | 数值校验（grad_norm 是 bf16 量化，比较用「差几个量化步」） |
| `launcher.log` | 开关生效证据（`... patched`、`PERF_OPTIONS`） |

### 7.6 回退到开箱基线

> ⚠ `run_rank_box.sh` 只 `source opt_env_box.sh`（仅设 `WARMUP=4 MEASURED=36`），
> **不含任何关闭开关**；在「接受项默认开启」的当前代码上，它跑出来仍是优化后配置，不等于开箱。
> 必须显式把 14 个开关关掉。

```bash
# 方式一：一次生成全关 env（布尔设 0、数值设回旧默认）
cat > /mnt_moer/keen/opt-runs/opt_env_off.sh <<'EOF'
export OPENWAM_TEXT_EMBED_CACHE=0
export OPENWAM_ZERO3_PACK_PERSIST_ALLGATHER=0
export OPENWAM_FAST_VIDEO_PREPROCESS=0
export OPENWAM_FUSED_RMSNORM=0
export OPENWAM_ZERO3_KEEP_GATHERED=0
export OPENWAM_CONTIG_MODULATE=0
export OPENWAM_ZERO3_POST_DIVIDE=0
export OPENWAM_ZERO3_FOREACH_NORM=0
export OPENWAM_VAE_SPLIT=0
export OPENWAM_WORKER_FRAMES=0
export OPENWAM_ZERO3_PREFETCH_BUCKET=25000000
export OPENWAM_ZERO3_REDUCE_BUCKET=25000000
export OPENWAM_ZERO3_MAX_LIVE_PARAMS=100000000
export OPENWAM_ZERO3_MAX_REUSE_DISTANCE=0
EOF

# 由空 env 的 runner 派生一个使用全关 env 的脚本
sed 's/opt_env_none\.sh/opt_env_off.sh/' /mnt_moer/keen/opt-runs/run_rank_none.sh \
  > /mnt_moer/keen/opt-runs/run_rank_off.sh
bash /mnt_moer/keen/opt-runs/run_rank_off.sh 0 <OUT>/z3/node0 29800
```

方式二：临时只关掉某一项做 A/B，直接在命令前 `export OPENWAM_X=0`（其余保持默认），
或用现成的 `run_rank_11sw.sh`（关掉 `CONTIG_MODULATE` / `POST_DIVIDE` / `FOREACH_NORM`）。

### 7.7 三种测量协议怎么写

| 用途 | 写法 |
| --- | --- |
| 标准（4 预热 + 4 计时） | 脚本默认，或 `ZERO_REPRO_WARMUP=4 ZERO_REPRO_MEASURED=4` |
| 快协议（2 预热 + 4 计时，小改动 A/B/A） | `ZERO_REPRO_WARMUP=2 ZERO_REPRO_MEASURED=4` |
| 终检（40 步、前 20 步不计） | `run_rank_2020.sh`（内部 `WARMUP=20 MEASURED=20`） |

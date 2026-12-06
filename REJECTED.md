# OpenWAM 双机 ZeRO-3 优化：被拒绝的尝试

> 这是 [OPTIMIZATION.md](OPTIMIZATION.md) 的配套记录：主文档只写**已接受并默认开启**的优化，
> 所有试过但没收益的改动集中在这里。每条都按同一个格式写：
> **开关 → 想法 → 实测 → 无法提升的根因 →（什么时候可以翻案）**。
>
> 测量协议、基线、数值判据、集群信息都在主文档 §1–§2，这里不重复。
> 编号 R1–R28 为本文件独立编号，与主文档的 #1–#12 不重叠。
> 每条根因统一按 **现象 / 机制 / 量级 / 边界** 四段展开：现象是运行时实际观察到什么，机制是为什么，
> 量级说明为什么不足以覆盖收益，边界给出什么条件下结论会变。

## 条目一览

- **A. 通信**：R1 通道/QP · R2 LL128 · R3 传输缓冲 · R4 合并大 collective · R5 关闭预取
- **B. 分桶与持久化**：R6 细分桶 · R7 常驻上限调小 · R8 常驻上限调大 · R9 全部持久 · R10 跳过 AVAILABLE · R11 参数常驻首评
- **C. 显存与调度**：R12 延后同步 · R13 步末侧流 prepare · R14 forward 后侧流 prepare
- **D. 图与编译**：R15 VAE graph · R16 DiT block 编译
- **E. 算子与精度**：R17 RoPE fp32 · R18 addcmul · R19 关 attention checkpoint · R20 channels_last_3d
- **F. 切分与拷贝**：R21 VAE 切分档位 · R22 foreach 拷贝
- **G. 早期评估**：R23 AdaLN 连续化首评（后被接受）
- **H. 算子替换**：R24 deep_gemm / cublaslt / mate / flash_attn_3 / apex · R27 mate/muDNN 融合算子 · R28 muDNN 卷积算法
- **J. 通信环境变量**：R29 `MCCL_CROSS_NIC`（另有 R1–R3 的 QP/协议/缓冲）
- **I. 梯度归约布局**：R25 用 all_reduce 换掉 cat · R26 放大预取桶

## A. 通信

### R1 MCCL 通道 / QP 扩容（2026-12-04）

- **开关**：`MCCL_IB_QPS_PER_CONNECTION=4`、`MCCL_MIN_NCHANNELS=8`、`MCCL_MAX_NCHANNELS=16`
- **想法**：更多 channel 与 QP 提高跨机 collective 带宽。
- **实测**：P50 2391.8（累计），比对照 2317.4 **慢 3.2%**；grad_norm 一致。
- **根因**：
  - **现象**：P50 2391.8 vs 对照 2317.4（+3.2%），grad_norm 一致（说明计算未变，只是变慢）
  - **机制**：8 张 HCA 的链路带宽已经打满；MCCL 的 channel/QP 数只决定*并发链路条数*，不增加每条 IB 链路的带宽，反而增加 QP 建连与 host 侧轮询开销。
  - **量级**：跨机 AllGather 是 12 GB 级大传输，属于**带宽受限**而非延迟受限；加 channel 不会提高有效带宽，开销却按 QP 数线性上涨。
  - **边界**：只有当单次 collective 很小（延迟受限，百 KB 级）时，加 channel 才可能降低排队延迟。

### R2 MCCL 协议 LL128（2026-12-05）

- **开关**：`MCCL_PROTO=LL128`
- **想法**：换低延迟协议降低集合通信时延。
- **实测**：P50 1990.5，比 1919.1 **慢 3.7%**；backward 826→865 ms、forward 949→968 ms。
- **根因**：
  - **现象**：+3.7%，且 forward 949→968、backward 826→865 **两段都变慢**（说明是通信本身退化，不是某一侧被挤占）
  - **机制**：LL128 协议用小包（128 B 有效载荷）换低延迟，每包固定开销占比高；12 GB 级传输需要大包流水才能跑满带宽。
  - **量级**：包越小，协议头/校验占比越大 → 有效带宽下降，传输时间按比例变长。
  - **边界**：小消息、低延迟场景（例如每步只 all_reduce 几 KB 的同步量）才应改用 LL128。

### R3 MCCL 传输缓冲加倍（2026-12-05）

- **开关**：`MCCL_BUFFSIZE=8388608`（默认 4 MB → 8 MB）
- **想法**：加大传输缓冲提升 12 GB 参数 AllGather 的带宽利用率。
- **实测**：P50 2497.4，**慢 25.0%**；forward 963→1144 ms、backward 878→1204 ms。
- **根因**：
  - **现象**：+25.0%，forward 963→1144、backward 878→1204，退化幅度远超任何通信侧可能收益
  - **机制**：`MCCL_BUFFSIZE` 是每卡每通道的 staging 缓冲；翻倍后每卡多占 8 MB × 通道数的**驻留**内存。本配置已用 `KEEP_GATHERED` 常驻 12 GB 参数，再挤占激活空间会让分配器复用变差、峰值更高。
  - **量级**：真实代价不在通信（缓冲变大对 12 GB 传输的带宽几乎无影响），而在显存压力传导到计算侧。
  - **边界**：显存宽裕时（不开常驻、batch 更小）才值得重测；当前 85.8 GB/卡已接近上限。

### R4 把参数 AllGather 合成一个 12 GB collective（2026-12-05）

- **开关**：`OPENWAM_ZERO3_SINGLE_ALLGATHER=1`
- **想法**：把按 shard 大小分成的 121 个 AllGather 合成 1 个，减少调用开销。
- **实测**：P50 2031.6（同时段对照 2011.0），**慢 21 ms**；另有一次同配置运行在 collective 里挂死。
- **根因**：
  - **现象**：+21 ms（同时段对照 2011.0），另有一次同配置运行在 collective 里挂死
  - **机制**：121 个小 AllGather 每个只覆盖一段参数，**可以提前发起并与前后计算重叠**；合成一个 12 GB 大 collective 后，必须等所有参数就绪才能开始、下游也要等它整体完成，等于把可重叠的流水压成一次串行等待。
  - **量级**：重叠收益 > 调用开销的节省；12 GB 单包对 MCCL 的分片/流水也不友好（一次挂死即为佐证）。
  - **边界**：若某配置下 collective 完全无法重叠（无计算可藏），大包才可能更优。

### R5 关掉参数预取（2026-12-05）

- **开关**：`OPENWAM_ZERO3_PREFETCH_BUCKET=1`（现值 1e8）
- **想法**：第 #9 项让参数常驻后，预取似乎是纯开销（还有 2528 次 `wait` 的 concat）。
- **实测**：P50 1976.5（同时段对照 1794.6），**慢 182 ms**；forward 1049 vs 945、backward 881 vs 788。
- **根因**：
  - **现象**：+182 ms（forward 1049 vs 945、backward 881 vs 788），与单次参数 gather 的量级一致
  - **机制**：预取的作用是*提前发起 gather、把等待藏进计算*；`KEEP_GATHERED` 只保证参数不被释放，**不代表 gather 已完成或已排在正确时机**。去掉预取后，gather 直接落在关键路径上。
  - **量级**：+182 ms ≈ 一次 12 GB 参数 gather 的完全暴露成本（原本大部分被计算遮住）。
  - **边界**：若参数真正长期驻留且完全不需再 gather（例如全部持久 + 单桶），预取才可能变成纯开销。

---

## B. 分桶、常驻与持久化

### R6 更细的通信分桶（2026-12-05）

- **开关**：`OPENWAM_ZERO3_{PREFETCH,REDUCE}_BUCKET=50000000`（100M → 50M）
- **想法**：更小的桶让 ReduceScatter 更早与 backward 重叠。
- **实测**：P50 2066.2，**慢 7.7%**（按复测 1968.3 也慢 5.0%）。
- **根因**：
  - **现象**：+7.7%（复测 1968.3 仍 +5.0%）
  - **机制**：桶数翻倍 → collective **调用次数**翻倍；每次 collective 都有固定开销（建链、staging、host 侧同步与调度），这些开销发生在发射/同步窗口，重叠吃不掉。
  - **量级**：调用次数按桶数线性增长，而重叠带来的收益增长更慢，二者交叉后整体变慢。
  - **边界**：互联延迟极低、单次开销可忽略的场景（如单机 NVLink）里细桶可能更优。

### R7 常驻参数上限调到 2 亿（2026-12-05）

- **开关**：`OPENWAM_ZERO3_MAX_LIVE_PARAMS=2000000000`
- **想法**：少常驻一些参数，让 forward 的 gather 变成「前面按需 + 后面预取」，从而与计算重叠。
- **实测**：P50 2219.1，**慢 15.1%**；backward 826→1027 ms。
- **根因**：
  - **现象**：+15.1%，backward 826→1027（单 backward 就慢 200 ms）
  - **机制**：`max_live_parameters` 限制**同时存活的参数量**；超出上限的参数会被释放，等到 backward 需要时再重新 gather——同一份参数被通信两次。
  - **量级**：参数总量 6.02 B ≈ 6e9 元素，设成 2e9 会把大部分参数排除在常驻之外；backward 阶段的重取次数与超出量成正比。
  - **边界**：显存不足以全量常驻时，释放-重取是必要代价；本配置显存够（峰值约 70 GB / 85.8 GB），所以全量常驻更优。

### R8 常驻参数上限调到 200 亿（2026-12-05）

- **开关**：`OPENWAM_ZERO3_MAX_LIVE_PARAMS=20000000000`
- **想法**：既然全量常驻最好，那再放宽一点是不是能消掉预取 gather？
- **实测**：P50 1837.2（同时段对照 1794.6），**慢 43 ms**；backward 821.5 vs 788.0。
- **根因**：
  - **现象**：+43 ms（backward 821.5 vs 788.0）
  - **机制**：放宽上限并不会减少预取 gather——预取由 `stage3_prefetch_bucket_size` 与调度策略决定；上限放宽只是让更多参数可同时存活，常驻占用上升、可用显存下降，分配器压力变大。
  - **量级**：43 ms 与显存压力导致的分配/复用退化同量级；预取 gather 次数不变。
  - **边界**：显存完全无压力时该改动可能是中性的；但没有任何机制能让它减少 gather 次数。

### R9 全部参数标成持久（2026-12-05）

- **开关**：`OPENWAM_ZERO3_PERSIST_THRESHOLD=100000000000`（现值 1e5）
- **想法**：持久参数不参与释放/重建，全部持久应该最省。
- **实测**：运行失败，rank 3 报 `MUSA error: unknown error` 并 SIGABRT（-6）。
- **根因**：
  - **现象**：运行失败：rank 3 报 `MUSA error: unknown error` 并 SIGABRT（-6），无计时数据
  - **机制**：`persist_threshold` 的语义是「**小于**该元素数的参数才常驻」；设成 1e11 远大于全部参数量（6.02 B），等于把**所有**参数标成常驻，再叠加 `KEEP_GATHERED` 的 12 GB，显存直接耗尽。
  - **量级**：每卡 85.8 GB：bf16 参数 12 GB + fp32 master 24 GB + 优化器状态 ≈48 GB 已接近上限，没有任何余量再让全量持久。
  - **边界**：该阈值只能用来「少驻留」（减少小参数的重建 gather），不能反向用于「多驻留」；换更大显存或 ZeRO-2 时需重估。

### R10 跳过已 AVAILABLE 参数的重建 gather（2026-12-05）

- **开关**：`OPENWAM_ZERO3_SKIP_AVAILABLE_GATHER=1`
- **想法**：第 #9 项之后，`_post_step` 的 12 GB 重建 gather 应该是白做的，按 `ds_status` 过滤掉。
- **实测**：P50 1777.9（快协议，同时段 1794.6）、4/4 协议 1809.1（同窗口 1834.1 量级）；
  优化器阶段 **101.2 vs 102.2 ms**，没有变化。
- **根因**：
  - **现象**：优化器阶段 101.2 vs 102.2 ms（无变化），P50 在噪声内
  - **机制**：`KEEP_GATHERED` 之后 `_post_step` 的参数重建 gather 已被跳过，剩下的 67.3 ms AllGather 来自 forward 的 `partition_parameters.wait` **预取路径**（2528 次 concat），不是「重建」。所以按 `ds_status` 过滤 AVAILABLE 参数时**没有对象可过滤**。
  - **量级**：过滤命中 0 次，逻辑上不可能改变时间。
  - **边界**：只有去掉 `KEEP_GATHERED`、让重建 gather 回来时，这个过滤才有意义（但仍然去不掉预取路径）。

### R11 参数常驻的第一步（2026-12-05，后来被 #9 取代）

- **开关**：`OPENWAM_ZERO3_KEEP_GATHERED=1`
- **想法 / 实测**：当时实测 1933.6（对比 1919.1，−0.7%，噪声内）：优化器阶段确实 153→101 ms，
  但 forward/backward 略慢，整步无收益。
- **根因**：
  - **现象**：首评 1933.6 vs 1919.1（−0.7%，噪声内）；但优化器阶段确实 153→101 ms
  - **机制**：常驻 12 GB 压低可用显存，forward/backward 各慢几毫秒，把通信侧收益抵消掉；收益大小取决于「省下的 gather」与「显存压力导致的计算变慢」之差。
  - **量级**：通信健康时重建 gather 只占约 50 ms，扣掉计算侧损失后≈0；通信退化时（当日优化器阶段 154→354 ms）重建 gather 变成 200 ms 级，同一开关变成 **−258 ms**。
  - **边界**：**这是「收益依赖通信状态」的典型例子**：换网络/换 MCCL 版本/集群负载变化都要重测；最终它以 #9 被接受。
- **翻案**：同一天晚些时候通信退化（优化器阶段 154→354 ms），同一开关变成 **−258 ms** 的最大单项，
  并在 health 窗口下仍换来 154→104 ms。**结论：这个开关的收益取决于通信状态，最终仍被接受为主文档 #9。**

---

## C. 显存与调度

### R12 延后 host 同步（2026-12-05）

- **开关**：`OPENWAM_DEFER_SYNC=1`
- **想法**：把每步的 loss 有限性检查与 grad_norm `.item()` 延后到运行结束，避免 host 同步排空异步队列。
- **实测**：P50 1984.1，比最好值 1919.1 **慢 2.4%**（噪声内偏慢）；grad_norm 一致、loss 差 1.3e−5。
- **根因**：
  - **现象**：+2.4%（噪声内偏慢）
  - **机制**：trace 里 47 ms 的 `aten::norm` 空隙是 **profiling 放大**出来的：开启 profiler 后每个 kernel 多一层记录开销，host 侧更慢，空隙被放大；非 profile 运行并不存在这段空隙。真正需要 host 同步的点（loss 有限性检查、grad_norm `.item()`）每步只有 1–2 次。
  - **量级**：扣掉被放大的部分后，可省的同步时间不足 1 ms。
  - **边界**：若某实现每步有大量 `.item()`/同步（如逐层打印、逐步调学习率），延后同步才有价值。

### R13 步末侧流重叠 prepare（2026-12-04）

- **开关**：`OPENWAM_PREPARE_OVERLAP=1`（步末版）
- **想法**：把下一步的 VAE 预处理放到侧流，与当前步 optimizer 的尾巴重叠。
- **实测**：P50 1991.0，**慢 0.9%**；grad_norm 一致。
- **根因**：
  - **现象**：+0.9%
  - **机制**：步末 GPU 已在等 optimizer 收尾；侧流启动 VAE 后，下一步 forward 前仍要 `wait` event。VAE 需要约 266 ms，而 optimizer 尾巴只有约 100 ms 且其中还有一部分是通信。
  - **量级**：可藏窗口 < 需求，等待只是从「prepare 段」挪到「forward 前」，总时长不变。
  - **边界**：若 optimizer 阶段显著更长（如 CPU offload、更多 bucket 收尾）或存在更长的空闲段，才可能藏住。

### R14 forward 之后侧流预取 prepare（2026-12-05）

- **开关**：`OPENWAM_PREPARE_OVERLAP=1`（forward 后版）
- **想法**：在 forward 之后、backward 之前用侧流启动下一步的 VAE，和 backward 重叠。
- **实测**：P50 1946.4，−1.4%（噪声内）；`prepare_times` 显示 prepare 段已被完全遮住（0 ms），
  但侧流调用本身仍在主线程阻塞约 293 ms——阻塞点只是从 prepare 段搬到预取段。
- **根因**：
  - **现象**：prepare 段被完全遮住（0 ms），但主线程仍阻塞约 293 ms，整体 −1.4%（噪声内）
  - **机制**：MUSA 的侧流提交在 host 侧需要等资源就绪（分配器/stream 依赖），因此**阻塞点从 prepare 段搬到了预取段**；另外线程化预取在同一栈上触发过 SIGSEGV，不可用。
  - **量级**：host 侧提交时间没有减少，只是换了位置；GPU 侧并行没有换来墙钟下降。
  - **边界**：需要 host 侧真正异步的提交能力（或 CUDA graph 固定地址消除分配）才能重叠；当前栈不具备。

---

## D. 图与编译

### R15 VAE MUSA graph 捕获（2026-12-05）

- **开关**：`OPENWAM_VAE_GRAPH=1`
- **想法**：把冻结 VAE 的 9 个时间块捕获成一张图，用一次 replay 消掉块间的 host 阻塞。
- **实测**：捕获失败——`MUSA error: operation not permitted when stream is capturing`。
- **根因**：
  - **现象**：捕获失败：`MUSA error: operation not permitted when stream is capturing`
  - **机制**：VAE 路径里 muDNN 在建 conv 前会分配 workspace，而 capturing 期间**禁止任何内存分配**；这是驱动/算子库的限制，不是模型代码写错。
  - **量级**：一次捕获失败即回退原路径，且历史版本还有「失败后每步重试」的放大 bug（已修）。
  - **边界**：muDNN 提供 graph-safe 的预分配 workspace（或允许指定 workspace 缓冲）后可以重试。

### R16 DiT block 用 inductor 编译（2026-12-05）

- **开关**：`OPENWAM_COMPILE_DIT_BLOCK=1`
- **想法**：用 `torch.compile` 融合 DiT block 里前向约 5000 个 elementwise 小 kernel。
- **实测**：P50 2012.4，**慢 4.9%**（比 1960 中位数也慢 2.6%）；backward 826→889 ms。
- **根因**：
  - **现象**：+4.9%（backward 826→889，退化集中在 backward）
  - **机制**：`fullgraph=False` 下 inductor 把 block 切成多个子图，每次子图调用都有 dispatch/guard 开销；DiT 的 backward 是**重算路径**，激活重算产生的额外 kernel 抵消了 elementwise 融合的收益。
  - **量级**：forward 有小幅收益，backward 损失更大，整步为负；backward 的额外 kernel 数与重算的 block 数成正比。
  - **边界**：`fullgraph=True` + 静态 shape + 更少的 guard 时才可能净收益（本模型有动态 mask/positional 参数，未尝试）。

---

## E. 算子与精度

### R17 RoPE 改成 fp32 旋转（2026-12-05）

- **开关**：`OPENWAM_ROPE_FP32=1`
- **想法**：`rope_apply` 把 q/k 上采样到 fp64 做 complex128 乘再转回 bf16，认为这是大头（早期 trace 记为 73 ms）。
- **实测**：kernel 级 fp64 unary 只有 **10.5 → 0.6 ms**（−10 ms）；端到端未测出；
  loss 差 ≤1 bf16 ulp（微基准 maxdiff 0.03125）。
- **根因**：
  - **现象**：kernel 级 fp64 unary 10.5 → 0.6 ms（−10 ms）；端到端未测出；loss 差 ≤1 bf16 ulp
  - **机制**：早期 73 ms 的 RoPE 记录来自另一个实现/配置版本；当前配置下 RoPE 只剩约 10 ms 的 fp64 unary，其余是 bf16 逐元素操作，已经被其他优化覆盖。10 ms 低于 4 步协议的单次噪声（±25 ms）。
  - **量级**：收益 < 噪声，且需要改精度（fp64→fp32）——按契约属于「不降精度」的边界项。
  - **边界**：若序列更长/分辨率更高使 RoPE 相关 kernel 重新变大，值得重测（届时也需重新评估精度影响）。

### R18 AdaLN 用 addcmul 融合（2026-12-05）

- **开关**：`OPENWAM_FUSED_MODULATE=1`
- **想法**：`x*(1+scale)+shift` 两次逐元素 kernel 合成一次 `torch.addcmul`，省一整趟读写。
- **实测**：P50 1837.9（同时段 1794.6），**慢 43 ms**；forward 959 vs 945、backward 827 vs 769；
  loss 第 5 位有小差（3.50982 vs 3.50989）。
- **根因**：
  - **现象**：+43 ms（forward 959 vs 945、backward 827 vs 769）；loss 第 5 位有小差（3.50982 vs 3.50989）
  - **机制**：muDNN 对 `addcmul` 的广播形式（[B,S,D] × [B,S,D] + [B,S,D]）没有专用向量路径，退化成通用/非连续 kernel，比两次独立逐元素 kernel 更慢；同时 addcmul 改变了浮点运算顺序，**不是按位等价**。
  - **量级**：两次逐元素 kernel 各是纯仿射读写的满带宽 kernel，而 addcmul 的广播路径效率更低——省一趟读写反而更慢。
  - **边界**：若 muDNN 提供融合 FMA 的逐元素算子（或 mate 的带反向的 fused 版本）可重试；单独看这条，收益方向与实现质量强相关。

### R19 关掉 attention 的 checkpoint（2026-12-05）

- **开关**：`OPENWAM_NO_ATTN_CKPT=1`（`mot_checkpoint_mixed_attn=True` → False）
- **想法**：不重算 SDPA，直接保存 q/k/v 激活。
- **实测**：P50 2031.8（同时段对照 2011.0），**慢 21 ms**；backward 830 vs 750。
- **根因**：
  - **现象**：+21 ms（backward 830 vs 750）
  - **机制**：SDPA 重算只花注意力的 FLOPs（约占整步 FLOPs 的个位数百分比），而保存 q/k/v 需要额外 3 份 [B,H,S,D] 激活的**显存写入 + 反向回读**，并挤占激活空间导致分配器压力。
  - **量级**：重算成本 < 保存/回读成本；且激活空间被挤占后 backward 的其他分配也变慢。
  - **边界**：若注意力占 FLOPs 比例很高（长序列 + 小 FFN）或显存极宽裕，保存激活可能更优。

### R20 VAE conv 用 channels_last_3d（2026-12-05）

- **开关**：无（微基准验证）
- **想法**：避免 muDNN 在每次 conv3d 前的 NCDHW↔NHWC 转置（trace 里 `CopyTranspose` 约 37 ms）。
- **实测**：同一 conv3d（`[2,16,9,48,40]` bf16）NCDHW **0.07 ms** vs channels_last_3d **0.09 ms**，
  且输出不是 cl3d。
- **根因**：
  - **现象**：同一 conv3d（[2,16,9,48,40] bf16）：NCDHW 0.07 ms vs channels_last_3d 0.09 ms，且输出不是 cl3d
  - **机制**：muDNN 的 conv 走 ASM kernel，内部固定做 NCDHW→NHWC 转换；用 cl3d 只是把转置挪到别处并多一层 layout 维护，转换并没有消失。
  - **量级**：转置发生在算子内部，Python 层无论怎么排布都消除不掉；cl3d 还多了输入转换。
  - **边界**：muDNN 提供原生 NCDHW 输入的 ASM kernel 时才可能省掉转换。

---

## F. 切分与拷贝

### R21 VAE 子批切分档位复评（2026-12-05）

- **开关**：`OPENWAM_VAE_SPLIT=1 / 8`（现用 4）
- **想法**：第 #9 项之后显存不再紧张，重新看切分档位是否有更优点。
- **实测**：1→1793.1、4→1794.6、8→1784.6（同小时背靠背，快协议），三档在 ±10 ms 内。
- **根因**：
  - **现象**：三档 1 / 4 / 8：1793.1 / 1794.6 / 1784.6（同小时背靠背快协议），±10 ms 内
  - **机制**：VAE 编码是 9 次时间因果迭代的**串行**循环，每次 conv 都很小（[2,16,9,48,40] 级）；切分批次只是把一个 conv 换成更多更小的 conv，串行延迟不变。
  - **量级**：显存峰值随切分下降（这是 #7 的收益），但 GPU 时间与档位无关；三档差异落在噪声内。
  - **边界**：若单次 conv 大到接近打满算力（更大分辨率/更长帧），切分可能影响利用率，届时需重测。

### R22 打包 gather 用 `_foreach_copy_`（2026-12-05）

- **开关**：`OPENWAM_FOREACH_PACK=1`
- **想法**：把 #2 里 1038 次逐参数 `copy_` 换成一次 `torch._foreach_copy_`。
- **实测**：P50 1984.8，−0.6%（对比背靠背 1997.6，噪声内）；grad_norm 完全一致、loss 差 7e−5。
- **根因**：
  - **现象**：−0.6%（对比背靠背 1997.6，噪声内）；grad_norm 完全一致
  - **机制**：这 1038 次拷贝在 #2 的实现里已被 transpose-copy 吸收成少量大拷贝；`_foreach_copy_` 只能合并剩余的小拷贝，剩余量不足以产生可测差异。
  - **量级**：收益 < 噪声；且 foreach 仍要为每个张量生成描述符，收益随张量数增长但本次已无足够剩余量。
  - **边界**：若逐参数拷贝数量级更大（参数更多更碎、或关闭打包），foreach 才可能有意义。

---

## G. 早期评估（后来被翻案）

### R23 AdaLN 连续化的第一次评估（2026-12-05）

- **开关**：`OPENWAM_CONTIG_MODULATE=1`
- **想法 / 实测**：第一次只做 kernel 级验证：`launch_uncontig_kernel` 71.6 → 54.0 ms（−17.6 ms），
  但端到端 1859.7 vs 1832.2（噪声 ±25 ms），无法证明整步收益，当时搁置。
- **根因**：
  - **现象**：kernel 级确实少了 17.6 ms（71.6→54.0 ms），但单次 4 步协议的整步读数落在噪声里（1859.7 vs 1832.2）。
  - **机制**：4 步协议单次运行的噪声是 ±25 ms，17.6 ms 的效应**低于判定分辨率**；而且第一次只改了 `modulate`
    里两个小张量的 `.contiguous()`，没有覆盖 backward 中其余非连续路径。
  - **量级**：效应（17.6 ms）< 噪声（±25 ms），单次测量无法分辨；这与改动是否有效无关。
  - **边界/教训**：**「测不出」有时是判定方法的分辨率不足**，应换 A/B/A 快协议而不是直接判死；本项后来确实翻案。
- **翻案**：后来用「2 预热 + 4 计时」短协议做 A/B/A：1860.1 / 1833.7 → 1794.6，
  整步 **−39 ~ −65 ms**。说明 kernel 级的 17.6 ms 之外，backward 的非连续路径也受益。
  **该开关最终被接受，见主文档 #10。**

---

## H. 现成算子替换调研

### R24 deep_gemm / cublaslt / mate / flash_attn_3 / apex FusedAdam

- **想法**：按「高性能算子替换」的思路，逐个对比当前的 muDNN kernel。
- **实测**（大 GEMM：24960×3072×9216，bf16）：

| 候选 | 结果 | 结论 |
| --- | --- | --- |
| `F.linear`（muDNN ASM，现用） | 3.77 ms | 基准 |
| `deep_gemm.bf16_gemm_nt` | 3.67 ms | −2.7%，噪声内 |
| `cublaslt_gemm_nt` | 3.63 ms | −3.7%，噪声内 |
| `mate` 0.2.8 | 只有 varlen/kvcache 注意力与 GEMM 包装 | dense bool-mask 训练无适用算子 |
| flash attention | SDPA 已调度到 flash_musa；mask 版 22.2 ms/120 次 vs 无 mask 19.0 | 差 3 ms |
| `apex.optimizers.FusedAdam` | bf16 微基准快 2×（26.6 vs 52.9 ms/1B） | 真实优化器是 fp32-master（≈120 GB 流量、1.14 TB/s ≈ HBM 峰值），没有带宽可省；且会破坏 AdamW 复现契约 |

- **根因**：
  - **现象**：GEMM 差距 2.7–3.7%（都在噪声内）；mate 无适用算子；apex FusedAdam 在真实场景无带宽可省
  - **机制**：① muDNN 的 `musa_asm_bf16bf16bf16bf16gemm_*` 已针对本模型形状（24960×3072×9216）调优，deep_gemm/cublaslt 用相近的 tiling，差距在测量噪声内；② 优化器是**纯带宽**负载（6 B 参数 × 20 B ≈ 120 GB 流量 @ 1.14 TB/s ≈ HBM 峰值），换实现不能减少流量；③ 换优化器还会破坏 AdamW 复现契约。
  - **量级**：GEMM 侧的差距（2.7–3.7%）小于同小时噪声；优化器侧已到 HBM 峰值，没有可省带宽。
  - **边界**：形状显著变化（更小 M 或更大 N）、或引入 fp8 时重测；换优化器需先确认复现契约允许。

---

## I. 梯度归约布局

### R25 用 all_reduce 替掉交错拼接（按带宽账推算，未跑端到端）

- **想法**：`reduce_scatter_coalesced` 之所以要拼 12 GB 交错缓冲，是因为 reduce_scatter 只能散播连续分片；
  如果改成对「按参数顺序连续」的梯度桶直接 `all_reduce`，就不需要拼接。
- **实测数据**（2026-12-05，同一配置）：
  - 12 GB 交错拼接（`torch.cat`）：**35.7 ms / 6324 次**；
  - 单次 ReduceScatter（11.25 GB 有效流量）：**66 ms / 62 次**。
- **推算**：all_reduce 的有效流量是 reduce_scatter 的 2 倍（2·(N−1)/N vs (N−1)/N），
  通信 ≈66 → **≈132 ms**；省下 35.7 ms 拼接，净变化 **+30 ms**。
- **根因**：
  - **现象**：按实测数据推算：净变化 ≈ +30 ms（未跑端到端）
  - **机制**：拼接省的是**显存带宽**（12 GB 读 + 12 GB 写），而 all_reduce 多花的是**网络带宽**（有效流量从 (N−1)/N 变成 2(N−1)/N，即 +11.25 GB）；本集群瓶颈在网络侧（1.6 Tbps 量级）。
  - **量级**：以实测的 66 ms ReduceScatter 为基准，通信 ≈66→132 ms，省掉 35.7 ms 拼接后净 +30 ms。
  - **边界**：网络带宽翻倍（400G/800G 或更多 HCA）或梯度规模减半时，这个交换才可能划算。
- **何时可翻案**：网络带宽翻倍（如换 400G/800G 或更多 HCA），或梯度规模减半。

### R26 放大预取桶（2026-12-05）

- **开关**：`OPENWAM_ZERO3_PREFETCH_BUCKET=400000000`（现值 1 亿）
- **想法**：预取 AllGather 有 56 次、67 ms，放大桶让调用次数减半。
- **实测**：同小时 A/B/A：对照 **1846.4 / 1771.4**，变体 **1821.5**。
- **判定**：**无效**——两次对照本身相差 75 ms（> 2× 噪声 50 ms），窗口在漂移；
  变体正好落在两次对照之间，没有可分辨的效应。
- **根因**：
  - **现象**：同小时 A/B/A：对照 1846.4 / 1771.4，变体 1821.5；两次对照相差 75 ms > 2× 噪声 50 ms
  - **机制**：预取与计算重叠，桶大小只改变**调用次数**而不改变关键路径；同时该次窗口本身在漂移（backward 抖动使对照相差 75 ms），无法分辨 ≤20 ms 的效应。
  - **量级**：判定无效（不是「证明无收益」）：变体夹在两次对照之间，效应小于窗口漂移。
  - **边界**：需在更稳定的窗口重跑（连续 3 次对照差 < 2× 噪声）才能给出结论。

### R27 mate / muDNN 的融合算子替换（2026-12-05）

- **想法**：直接调用厂商库里的融合算子，把 AdaLN（norm+scale/shift+gate 残差）与 RoPE 合成一个 kernel。
- **发现**：`mate.norm` 确实提供了一整套 DiT 融合算子：

| 算子 | 是否能用于本训练 |
| --- | --- |
| `fused_dit_gate_residual_layernorm_scale_shift(input, residual, gate, scale, shift)` | ❌ 语义不符 |
| `fused_dit_gate_residual_layernorm_gamma_beta` / `fused_dit_residual_layernorm_scale_shift` | ❌ 同上 |
| `fused_qk_rmsnorm_rope(qkv, q_w, k_w, *, ppf, pph, ppw, ...)` | ❌ 只有前向 |
| `fused_add_rmsnorm` / `rmsnorm` / `fused_rmsnorm_silu` | ❌ 只有前向 |
| muDNN 的 `Concat`/`Binary`/`Unary` | ❌ 只有 C++ 接口，Python 侧只暴露 aten |

- **实测 1（形状是对口的）**：`fused_dit_gate_residual_layernorm_scale_shift` 要求
  `input [batch, rows, 3072]`（正是本模型 hidden size），并且接受从 `[B,S,6,D]` 切出来的
  gate/scale/shift 分片（row stride = 6×3072），返回 `(residual_out, norm_out)` ——
  和本模型的 AdaLN 结构一一对应。
- **实测 2（语义不对）**：读它的 tilelang 源码，归一化是
  `mean = sum_x/hidden; variance = sum_sq/hidden − mean²; (x−mean)·inv_std`，
  即 **LayerNorm**；Wan2.2 DiT 用的是 **RMSNorm**（不减均值）。实测相对误差：
  `LN·(1+scale)+shift` = 3.6e−3，`RMS·(1+scale)+shift` = 8.3e−3，
  残差项本身的 bf16 噪声底 1.9e−3 —— 它算的是 LN，换上去等于改模型数学。
- **实测 3（没有反向）**：`mate.norm` 全部是推理 kernel（该模块里唯一的反向是 `mate.fmha_backward`，
  属注意力）。训练要用必须自己写 backward，超出「env 开关 + 可 A/B」的范围。
- **实测 4（量级也不够）**：`mate.norm.rmsnorm` 前向 0.250 ms vs aten `F.rms_norm` 0.305 ms（−18%），
  每步 60 次 ≈ **3.3 ms**，低于噪声门槛。
- **根因**：
  - **现象**：形状完全对口（input [B,S,3072]、gate/scale/shift 接受 [B,S,6,D] 分片），但语义为 LayerNorm、且无反向；可用的 rmsnorm 仅值 3.3 ms
  - **机制**：厂商融合算子面向「**推理** + LayerNorm 系 DiT」：归一化里显式减均值（实测 LN 公式误差 3.6e−3、RMS 公式 8.3e−3，而残差项 bf16 噪声底 1.9e−3，说明它算的是 LN）；`mate.norm` 全部没有 backward（模块里唯一的反向是 `mate.fmha_backward`，属注意力）。
  - **量级**：本模型是训练 + RMSNorm：换成 LN 等于改模型数学；没有反向则根本无法训练。可用替代 `mate.norm.rmsnorm` 只比 aten 快 18%（0.250 vs 0.305 ms/次），每步 60 次 ≈ 3.3 ms，低于噪声门槛。
  - **边界**：mate 提供 **RMSNorm 版 DiT 融合算子且带 backward**，或 muDNN 开放 Python 侧融合接口时可翻案。
- **何时可翻案**：mate 提供 RMSNorm 版 DiT 融合算子并带 backward；或 muDNN 开放 Python 侧融合接口。

### R28 muDNN 卷积算法选择（VAE conv，2026-12-05）

- **想法**：VAE 的 conv3d 前向+反向占 **285 ms**（`aten::convolution_overrideable` 179 ms + `conv_512` 106 ms），
  想换更快的卷积算法（Winograd → 3×3×3 核理论可省 30%+）。
- **查源码**（`sh-code.mthreads.com/sw/muDNN` → `release_musa_4.3.0`）：
  - muDNN 确实暴露四种算法：`IMPLICIT_GEMM / DIRECT / WINOGRAD_NONFUSED / GEMM`
    （`include/mudnn/api/config/convolution_algo.md`）；
  - 但**算法由调用方选定**，muDNN 自身不做 autotune；
  - muDNN 的运行时环境变量只有日志与 profiling 两项（`src/utils/logging.cc`、`src/platform/device.cc`），
    **没有任何卷积算法/autotune 开关**；
  - torch_musa 的 Python 层只暴露 `torch.backends.mudnn.flags`（tf32），没有 conv 算法接口。
- **根因**：
  - **现象**：VAE conv 占 285 ms（`convolution_overrideable` 179 + `conv_512` 106），但无法从 Python 换算法
  - **机制**：muDNN 只暴露算法枚举（`IMPLICIT_GEMM / DIRECT / WINOGRAD_NONFUSED / GEMM`），**选择权在调用方**；muDNN 自身不做 autotune，运行时环境变量只有日志与 profiling；torch_musa 的 Python 层只暴露 `torch.backends.mudnn.flags`（tf32）。
  - **量级**：算法选择写死在 torch_musa 的 C++ 侧，Python 层没有接口，也没有任何 env 可以绕过。
  - **边界**：torch_musa 暴露 conv 算法开关、或允许本地编译带算法的扩展时可翻案（Winograd 对 3×3×3 理论上仍有余量）。
- **何时可翻案**：torch_musa 暴露 conv 算法开关，或允许本地编译带算法的扩展。


### R29 MCCL 跨 NIC 路由 `MCCL_CROSS_NIC=1`（2026-12-06）

- **开关**：`MCCL_CROSS_NIC=1`（MCCL 运行时环境变量，仓库里 `strings libmccl.so` 可确认存在）
- **想法**：8 张 HCA 跨 rail；开启跨 NIC 路由让 collective 在多 rail 上更均匀，提高 AllGather/ReduceScatter
  （合计约 133 ms）的带宽利用率。
- **实测**（三组同小时背靠背 A/B/A，4 步快协议，P50）：

| 组 | 对照 | 变体 | 差异 |
| --- | ---: | ---: | ---: |
| 17:04–17:22 | 1874.1 / 1831.1 | 1824.8 / 1810.0 | 变体最好值 1810.0，比小对照低 21.1 ms（< 噪声 25） |
| 17:38–17:43 | 1834.4 | 1799.3 | 低 35.1 ms（backward −26.3 ms），但第二次对照运行失败 |
| 18:23–18:33 | **1813.5 / 1812.8** | **1831.5** | 变体比两次对照**高 18.0–18.7 ms**（对照组差 0.7 ms，窗口极稳） |

- **根因**：
  - **现象**：三组里两组显示变体略好（−21 / −35 ms）、一组显示变体更差（+18 ms）；最干净的一组
    （对照 1813.5 / 1812.8，仅差 0.7 ms）变体反而**慢了 18 ms**。
  - **机制**：跨 NIC 路由改变的是**流量在多 rail 上的分配**；本集群 8 张 HCA 由同一 `bond0`/rail 拓扑承载，
    默认路由已按 rail 亲和分配，打开跨 NIC 后 collective 的 QP 会跨 rail 取路径 → 增加一跳与重排，
    对**同一节点内 8 卡**是负收益；只有当单卡流量超过单 rail 带宽、需要聚合多 rail 时才可能受益。
  - **量级**：真实效应量级与本机同小时噪声（±25 ms）同阶——三组结果方向不一致即可判定「不可复现」；
    干净窗口那组的 +18 ms 是唯一方向明确的一次测量。
  - **边界**：换多 rail 满配的 NIC 拓扑（每卡独占 rail、单 rail 打满）或 MCCL 版本更新后重测；
    当前拓扑下不成立。
- **翻案条件**：换成 rail 优化网络 / 单卡带宽需求超过单 rail 时，重新做同小时 A/B/A（需两组对照都成功）。

## 这些结论在什么情况下需要重看

- **通信条件变化**：R11 就是例子——同一开关在通信退化时从「无收益」变成「−258 ms」。
  换网络、换 MCCL 版本、或集群负载明显变化时，A 组和 B 组值得重跑。
- **驱动/算子库升级**：R15（graph 捕获）、R20（cl3d）、R24（GEMM 替代）都可能随 muDNN/MUSA 驱动升级翻案。
- **模型或 batch 变化**：分桶（R6）、常驻上限（R7/R8）、VAE 切分（R21）的最优值都和参数规模、
  每卡 batch、序列长度强相关。
- **判定口径**：20 ms 级的改动需要「同小时 + 多跑几次 + kernel 级交叉验证」；
  单次 4 步协议的噪声就有 ±25 ms。

# OpenWAM 双机 ZeRO-3 优化：被拒绝的尝试

> 这是 [OPTIMIZATION.md](OPTIMIZATION.md) 的配套记录：主文档只写**已接受并默认开启**的优化，
> 所有试过但没收益的改动集中在这里。每条都按同一个格式写：
> **开关 → 想法 → 实测 → 无法提升的根因 →（什么时候可以翻案）**。
>
> 测量协议、基线、数值判据、集群信息都在主文档 §1–§2，这里不重复。
> 编号 R1–R24 为本文件独立编号，与主文档的 #1–#10 不重叠。

## 条目一览

- **A. 通信**：R1 通道/QP · R2 LL128 · R3 传输缓冲 · R4 合并大 collective · R5 关闭预取
- **B. 分桶与持久化**：R6 细分桶 · R7 常驻上限调小 · R8 常驻上限调大 · R9 全部持久 · R10 跳过 AVAILABLE · R11 参数常驻首评
- **C. 显存与调度**：R12 延后同步 · R13 步末侧流 prepare · R14 forward 后侧流 prepare
- **D. 图与编译**：R15 VAE graph · R16 DiT block 编译
- **E. 算子与精度**：R17 RoPE fp32 · R18 addcmul · R19 关 attention checkpoint · R20 channels_last_3d
- **F. 切分与拷贝**：R21 VAE 切分档位 · R22 foreach 拷贝
- **G. 早期评估**：R23 AdaLN 连续化首评（后被接受）
- **H. 算子替换**：R24 deep_gemm / cublaslt / mate / flash_attn_3 / apex · R27 mate/muDNN 融合算子 · R28 muDNN 卷积算法
- **I. 梯度归约布局**：R25 用 all_reduce 换掉 cat · R26 放大预取桶

## A. 通信

### R1 MCCL 通道 / QP 扩容（2026-12-04）

- **开关**：`MCCL_IB_QPS_PER_CONNECTION=4`、`MCCL_MIN_NCHANNELS=8`、`MCCL_MAX_NCHANNELS=16`
- **想法**：更多 channel 与 QP 提高跨机 collective 带宽。
- **实测**：P50 2391.8（累计），比对照 2317.4 **慢 3.2%**；grad_norm 一致。
- **根因**：8 张 HCA 已经打满，channel 数增加只放大 QP 建连与轮询开销，不增加有效带宽。

### R2 MCCL 协议 LL128（2026-12-05）

- **开关**：`MCCL_PROTO=LL128`
- **想法**：换低延迟协议降低集合通信时延。
- **实测**：P50 1990.5，比 1919.1 **慢 3.7%**；backward 826→865 ms、forward 949→968 ms。
- **根因**：LL128 适合小包低延迟场景；这里是 12 GB 级大传输，带宽利用率不如默认协议。

### R3 MCCL 传输缓冲加倍（2026-12-05）

- **开关**：`MCCL_BUFFSIZE=8388608`（默认 4 MB → 8 MB）
- **想法**：加大传输缓冲提升 12 GB 参数 AllGather 的带宽利用率。
- **实测**：P50 2497.4，**慢 25.0%**；forward 963→1144 ms、backward 878→1204 ms。
- **根因**：缓冲变大后每张卡的 staging 内存翻倍，挤占激活/参数常驻空间，反而拖慢计算。

### R4 把参数 AllGather 合成一个 12 GB collective（2026-12-05）

- **开关**：`OPENWAM_ZERO3_SINGLE_ALLGATHER=1`
- **想法**：把按 shard 大小分成的 121 个 AllGather 合成 1 个，减少调用开销。
- **实测**：P50 2031.6（同时段对照 2011.0），**慢 21 ms**；另有一次同配置运行在 collective 里挂死。
- **根因**：121 个小 collective 能与前后的计算重叠，合成一个 12 GB 的大 collective 后变成串行；
  且大包对 MCCL 的分片/流水不友好。

### R5 关掉参数预取（2026-12-05）

- **开关**：`OPENWAM_ZERO3_PREFETCH_BUCKET=1`（现值 1e8）
- **想法**：第 #9 项让参数常驻后，预取似乎是纯开销（还有 2528 次 `wait` 的 concat）。
- **实测**：P50 1976.5（同时段对照 1794.6），**慢 182 ms**；forward 1049 vs 945、backward 881 vs 788。
- **根因**：预取不是开销而是**遮掩**——去掉后 gather 延迟直接落到关键路径上。参数常驻并不等于
  gather 已经完成，backward 仍需要在正确的时机拿到分片。

---

## B. 分桶、常驻与持久化

### R6 更细的通信分桶（2026-12-05）

- **开关**：`OPENWAM_ZERO3_{PREFETCH,REDUCE}_BUCKET=50000000`（100M → 50M）
- **想法**：更小的桶让 ReduceScatter 更早与 backward 重叠。
- **实测**：P50 2066.2，**慢 7.7%**（按复测 1968.3 也慢 5.0%）。
- **根因**：桶数翻倍，collective 调用次数与每桶的固定开销（建链、staging、同步）成比例上升，
  重叠带来的收益抵不过调用开销。

### R7 常驻参数上限调到 2 亿（2026-12-05）

- **开关**：`OPENWAM_ZERO3_MAX_LIVE_PARAMS=2000000000`
- **想法**：少常驻一些参数，让 forward 的 gather 变成「前面按需 + 后面预取」，从而与计算重叠。
- **实测**：P50 2219.1，**慢 15.1%**；backward 826→1027 ms。
- **根因**：超出上限的参数在 backward 被**重新 gather**，等于把已经付过的通信费再付一遍。
  60 亿（≈全量）常驻才是对的。

### R8 常驻参数上限调到 200 亿（2026-12-05）

- **开关**：`OPENWAM_ZERO3_MAX_LIVE_PARAMS=20000000000`
- **想法**：既然全量常驻最好，那再放宽一点是不是能消掉预取 gather？
- **实测**：P50 1837.2（同时段对照 1794.6），**慢 43 ms**；backward 821.5 vs 788.0。
- **根因**：上限放宽后常驻参数更多、可用显存更少，分配器压力变大反而变慢；
  预取 gather 是 DeepSpeed 的调度策略，与该上限无关。

### R9 全部参数标成持久（2026-12-05）

- **开关**：`OPENWAM_ZERO3_PERSIST_THRESHOLD=100000000000`（现值 1e5）
- **想法**：持久参数不参与释放/重建，全部持久应该最省。
- **实测**：运行失败，rank 3 报 `MUSA error: unknown error` 并 SIGABRT（-6）。
- **根因**：持久 = 常驻，1e11 远大于全部参数量，显存直接不够。持久阈值只能用来「少驻留」。

### R10 跳过已 AVAILABLE 参数的重建 gather（2026-12-05）

- **开关**：`OPENWAM_ZERO3_SKIP_AVAILABLE_GATHER=1`
- **想法**：第 #9 项之后，`_post_step` 的 12 GB 重建 gather 应该是白做的，按 `ds_status` 过滤掉。
- **实测**：P50 1777.9（快协议，同时段 1794.6）、4/4 协议 1809.1（同窗口 1834.1 量级）；
  优化器阶段 **101.2 vs 102.2 ms**，没有变化。
- **根因**：stack trace 显示剩下的 AllGather 67.3 ms 走的是 `partition_parameters.wait` 的**预取**路径
  （2528 次 concat），不是重建；过滤 AVAILABLE 参数不会去掉它。

### R11 参数常驻的第一步（2026-12-05，后来被 #9 取代）

- **开关**：`OPENWAM_ZERO3_KEEP_GATHERED=1`
- **想法 / 实测**：当时实测 1933.6（对比 1919.1，−0.7%，噪声内）：优化器阶段确实 153→101 ms，
  但 forward/backward 略慢，整步无收益。
- **根因（当时）**：常驻 12 GB 参数压低可用显存，计算侧变慢抵消了通信侧的收益。
- **翻案**：同一天晚些时候通信退化（优化器阶段 154→354 ms），同一开关变成 **−258 ms** 的最大单项，
  并在 health 窗口下仍换来 154→104 ms。**结论：这个开关的收益取决于通信状态，最终仍被接受为主文档 #9。**

---

## C. 显存与调度

### R12 延后 host 同步（2026-12-05）

- **开关**：`OPENWAM_DEFER_SYNC=1`
- **想法**：把每步的 loss 有限性检查与 grad_norm `.item()` 延后到运行结束，避免 host 同步排空异步队列。
- **实测**：P50 1984.1，比最好值 1919.1 **慢 2.4%**（噪声内偏慢）；grad_norm 一致、loss 差 1.3e−5。
- **根因**：trace 里那 47 ms 的 `aten::norm` 空隙是 profiling 放大出来的，非 profile 运行时并不存在；
  延后同步没有可省的时间。

### R13 步末侧流重叠 prepare（2026-12-04）

- **开关**：`OPENWAM_PREPARE_OVERLAP=1`（步末版）
- **想法**：把下一步的 VAE 预处理放到侧流，与当前步 optimizer 的尾巴重叠。
- **实测**：P50 1991.0，**慢 0.9%**；grad_norm 一致。
- **根因**：步末 GPU 已接近空闲，侧流里的 VAE 等待仍落在下一步的计时窗口里。

### R14 forward 之后侧流预取 prepare（2026-12-05）

- **开关**：`OPENWAM_PREPARE_OVERLAP=1`（forward 后版）
- **想法**：在 forward 之后、backward 之前用侧流启动下一步的 VAE，和 backward 重叠。
- **实测**：P50 1946.4，−1.4%（噪声内）；`prepare_times` 显示 prepare 段已被完全遮住（0 ms），
  但侧流调用本身仍在主线程阻塞约 293 ms——阻塞点只是从 prepare 段搬到预取段。
- **根因**：MUSA 的侧流提交在 host 侧要等资源就绪；这一步不解决，重叠只是把等待挪个位置。
  另外线程化预取在同一栈上触发过 SIGSEGV，已放弃。

---

## D. 图与编译

### R15 VAE MUSA graph 捕获（2026-12-05）

- **开关**：`OPENWAM_VAE_GRAPH=1`
- **想法**：把冻结 VAE 的 9 个时间块捕获成一张图，用一次 replay 消掉块间的 host 阻塞。
- **实测**：捕获失败——`MUSA error: operation not permitted when stream is capturing`。
- **根因**：VAE 路径里的 muDNN workspace 分配不是 graph-safe（驱动层限制），不是模型代码的问题。
  捕获失败后自动回退原路径，并修掉了「失败后每步重试」的 bug。

### R16 DiT block 用 inductor 编译（2026-12-05）

- **开关**：`OPENWAM_COMPILE_DIT_BLOCK=1`
- **想法**：用 `torch.compile` 融合 DiT block 里前向约 5000 个 elementwise 小 kernel。
- **实测**：P50 2012.4，**慢 4.9%**（比 1960 中位数也慢 2.6%）；backward 826→889 ms。
- **根因**：融合收益被编译后的图切分与 dispatch 开销抵消；backward 的重算路径也没有被有效融合。

---

## E. 算子与精度

### R17 RoPE 改成 fp32 旋转（2026-12-05）

- **开关**：`OPENWAM_ROPE_FP32=1`
- **想法**：`rope_apply` 把 q/k 上采样到 fp64 做 complex128 乘再转回 bf16，认为这是大头（早期 trace 记为 73 ms）。
- **实测**：kernel 级 fp64 unary 只有 **10.5 → 0.6 ms**（−10 ms）；端到端未测出；
  loss 差 ≤1 bf16 ulp（微基准 maxdiff 0.03125）。
- **根因**：早期 73 ms 的量级来自另一个配置版本；在当前配置下 RoPE 已经不是大头，
  为 10 ms 改精度不划算。

### R18 AdaLN 用 addcmul 融合（2026-12-05）

- **开关**：`OPENWAM_FUSED_MODULATE=1`
- **想法**：`x*(1+scale)+shift` 两次逐元素 kernel 合成一次 `torch.addcmul`，省一整趟读写。
- **实测**：P50 1837.9（同时段 1794.6），**慢 43 ms**；forward 959 vs 945、backward 827 vs 769；
  loss 第 5 位有小差（3.50982 vs 3.50989）。
- **根因**：MUSA 上 `addcmul` 的广播路径比两次普通逐元素 kernel 更慢，且不是按位等价。

### R19 关掉 attention 的 checkpoint（2026-12-05）

- **开关**：`OPENWAM_NO_ATTN_CKPT=1`（`mot_checkpoint_mixed_attn=True` → False）
- **想法**：不重算 SDPA，直接保存 q/k/v 激活。
- **实测**：P50 2031.8（同时段对照 2011.0），**慢 21 ms**；backward 830 vs 750。
- **根因**：SDPA 的重算比保存/回读 q/k/v 激活更便宜——重算只花注意力 FLOPs，保存要额外 3 份
  显存流量，且挤占激活空间。

### R20 VAE conv 用 channels_last_3d（2026-12-05）

- **开关**：无（微基准验证）
- **想法**：避免 muDNN 在每次 conv3d 前的 NCDHW↔NHWC 转置（trace 里 `CopyTranspose` 约 37 ms）。
- **实测**：同一 conv3d（`[2,16,9,48,40]` bf16）NCDHW **0.07 ms** vs channels_last_3d **0.09 ms**，
  且输出不是 cl3d。
- **根因**：muDNN 内部照样转换，cl3d 只是多了一层 layout 维护开销；转置是算子内部行为，Python 层换不掉。

---

## F. 切分与拷贝

### R21 VAE 子批切分档位复评（2026-12-05）

- **开关**：`OPENWAM_VAE_SPLIT=1 / 8`（现用 4）
- **想法**：第 #9 项之后显存不再紧张，重新看切分档位是否有更优点。
- **实测**：1→1793.1、4→1794.6、8→1784.6（同小时背靠背，快协议），三档在 ±10 ms 内。
- **根因**：VAE 编码是 9 次时间因果迭代的串行循环，单次 conv 太小；切分批次只是把一个小的 conv
  换成几个更小的，不改变串行延迟。维持 4。

### R22 打包 gather 用 `_foreach_copy_`（2026-12-05）

- **开关**：`OPENWAM_FOREACH_PACK=1`
- **想法**：把 #2 里 1038 次逐参数 `copy_` 换成一次 `torch._foreach_copy_`。
- **实测**：P50 1984.8，−0.6%（对比背靠背 1997.6，噪声内）；grad_norm 完全一致、loss 差 7e−5。
- **根因**：这些拷贝已被 transpose-copy 实现吸收，`_foreach_copy_` 的收益小于噪声。

---

## G. 早期评估（后来被翻案）

### R23 AdaLN 连续化的第一次评估（2026-12-05）

- **开关**：`OPENWAM_CONTIG_MODULATE=1`
- **想法 / 实测**：第一次只做 kernel 级验证：`launch_uncontig_kernel` 71.6 → 54.0 ms（−17.6 ms），
  但端到端 1859.7 vs 1832.2（噪声 ±25 ms），无法证明整步收益，当时搁置。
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

- **根因**：muDNN 的 `musa_asm_bf16bf16bf16bf16gemm_*` 与这些库在同一水平；
  没有可以「白拿」的算子替换。再往下只能写融合 kernel（AdaLN+norm、VAE conv 布局），属 C++/muDNN 级改造。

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
- **根因**：拼接省下的是显存带宽，换上去的是网络带宽，而本集群的瓶颈在网络侧；
  交换不划算。除非把通信本身降一半，否则不成立。
- **何时可翻案**：网络带宽翻倍（如换 400G/800G 或更多 HCA），或梯度规模减半。

### R26 放大预取桶（2026-12-05）

- **开关**：`OPENWAM_ZERO3_PREFETCH_BUCKET=400000000`（现值 1 亿）
- **想法**：预取 AllGather 有 56 次、67 ms，放大桶让调用次数减半。
- **实测**：同小时 A/B/A：对照 **1846.4 / 1771.4**，变体 **1821.5**。
- **判定**：**无效**——两次对照本身相差 75 ms（> 2× 噪声 50 ms），窗口在漂移；
  变体正好落在两次对照之间，没有可分辨的效应。
- **根因**：预取与计算重叠，桶大小只改变调用次数而不改变关键路径；
  真要测需在更稳定的窗口重跑（连续 3 次对照差 < 2× 噪声）。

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
- **根因**：厂商融合算子是「推理 + LayerNorm 系 DiT」的设计；本模型是「训练 + RMSNorm」，
  两者都不匹配，且没有可用的反向。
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
- **根因**：算法选择在 torch_musa 的 C++ 侧写死，Python 层无法触及；要换算法必须改 torch_musa 或走
  `mudnn*` C++ API 自己写 kernel。
- **何时可翻案**：torch_musa 暴露 conv 算法开关，或允许本地编译带算法的扩展。

## 这些结论在什么情况下需要重看

- **通信条件变化**：R11 就是例子——同一开关在通信退化时从「无收益」变成「−258 ms」。
  换网络、换 MCCL 版本、或集群负载明显变化时，A 组和 B 组值得重跑。
- **驱动/算子库升级**：R15（graph 捕获）、R20（cl3d）、R24（GEMM 替代）都可能随 muDNN/MUSA 驱动升级翻案。
- **模型或 batch 变化**：分桶（R6）、常驻上限（R7/R8）、VAE 切分（R21）的最优值都和参数规模、
  每卡 batch、序列长度强相关。
- **判定口径**：20 ms 级的改动需要「同小时 + 多跑几次 + kernel 级交叉验证」；
  单次 4 步协议的噪声就有 ±25 ms。

# run_ab.py —— 双机 A/B/A 编排工具

`OPTIMIZATION.md` 里的每个接受项都要用「同小时背靠背 A/B/A」判定，而手敲这些命令很容易出错。
这个脚本把当时验证过的三件事固定下来：

1. **启动前清理**：两个 pod 上有残留的 `backend_entry`（上一次失败/超时的进程）会占住端口与共享内存，
   导致下一次运行在初始化阶段就 SIGSEGV（2026-12-06 连挂三次就是这么来的）。
   每次尝试前都等到两个 pod 都报告 **0 个** `backend_entry` 才启动。
2. **失败重试**：只有**每个 rank 都写出 `cuda_steps_r*.json`**（2×8 卡 = 16 个文件）才算成功，
   否则清理后重试，默认最多 3 次。
3. **契约判定**：读出每个计时步「16 个 rank 的最慢值」，算 P50，并按 `OPTIMIZATION.md` §6.6 判定：
   变体必须**低于两次对照的较小值**；两次对照自身相差必须 **≤ 2× 噪声**，否则判 `inconclusive`。

## 前置条件

- 在**能执行 `kubectl` 的机器**上运行（通常是跳板机），`--namespace`/`--pods` 指向训练 pod；
- 启动脚本与 env 文件已在共享卷上（默认 `/mnt_moer/keen/opt-runs`），例如 `run_rank_opt.sh` / `opt_env_11sw.sh`；
- pod 内仓库路径默认 `/mnt_moer/keen/S5000-zero3-reproduction`（提供 `.venv-openwam/bin/python`）。

## 用法

```bash
# 单次运行
tools/run_ab.py run --runner run_rank_opt.sh --tag smoke --warmup 4

# A/B/A：对照 run_rank_11sw.sh，变体 run_rank_p11.sh
tools/run_ab.py aba \
    --control-runner run_rank_11sw.sh \
    --variant-runner run_rank_p11.sh \
    --tag p11 --port-base 30100 --noise-ms 25
```

输出示例：

```
control A1: P50=1846.7 ms (ranks=16, steps=8)
variant  B : P50=1809.5 ms (ranks=16, steps=8)
control A2: P50=1794.7 ms (ranks=16, steps=8)
control spread: 52.0 ms (limit 50.0)
loss: max|d|=1.671e-04 (rel 0.0600%); grad_norm: max|d|=0.00000 (0/8 steps differ)
verdict: inconclusive - window drifted, re-run in a quieter window
```

退出码：`0` 变体胜 / `1` 有运行失败 / `2` 窗口漂移判无效 / `3` 变体未低于较小对照。

## 说明

- P50 默认跳过前 `--warmup` 个计时步（标准协议 4；40 步长跑用 20/20 时把 `--warmup 20` 传进来，
  并用 `--runner` 指向 `ZERO_REPRO_WARMUP=20 ZERO_REPRO_MEASURED=20` 的脚本）；
- 脚本只读 `cuda_steps_r*.json` / `losses_r*.json` / `grad_norms_r*.json`，**不改变**任何训练行为，
  也不接触凭据（`kubectl` 使用本机已有上下文）；
- 若 pod 名或路径不同，用 `--pods/--namespace/--repo/--out-root` 覆盖。

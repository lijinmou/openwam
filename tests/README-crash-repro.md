# crash-repro：退出码 1 的快速复现与归因

## 背景（2026-12-05/06 实测）

73 次正常完成、**7 次外层 `exit.json = {"returncode": 1}`（全部 `steps=0`，即在第一个计时步之前就崩了）**，
另有 5 次被 `-9` 强杀（人工止损/看门狗）。7 次失败的签名只有 3 类：

| 签名 | 出现于 | 日志特征 |
| --- | --- | --- |
| `SIGSEGV`（−11） | p11B、p11B2、cnA1、skipF 等 | `traceback : Signal 11 (SIGSEGV) received by PID …` |
| `MUSA error: unknown error`（−6） | perF 等 | `RuntimeError: MUSA error: unknown error`（多个 rank 同时） |
| `MCCL error`（−6） | sw12A2 等 | `Process group watchdog thread terminated with exception: MCCL error: unhandled system error` |

**同类判定**：三者都是"进程在首个计时步之前就死"（`steps=0`），差别只在信号/报错路径
（直接段错误 vs MUSA 报错后 abort vs 通信 watchdog abort）。按现有证据它们属**同一类环境/runtime 崩溃**，
不是某个开关的逻辑 bug——证据是同一 runner 换时段重跑就能成功（如 `run_rank_p11.sh`：13:23/13:26 两次崩，14:23 成功）。

**另一类，必须分开**：trace 的 `DistStoreError: Timed out after 901 seconds … 1/2 clients joined`
——不是崩溃，而是一端没起来（被看门狗杀掉/端口没通），另一端等满 901 s 后退出 1。

## 用法

```bash
# 1) 秒级：只测分类器（不需要集群、不需要 pod）
python3 tests/test_crash_repro.py            # 或 pytest tests/test_crash_repro.py
# 2) 真实复现：跑最多 N 次「0 预热 + 1 计时」的短任务，命中任一崩溃签名即判定复现
python3 tests/test_crash_repro.py --mode live --attempts 6 \
    --pods openwam-smoke-0 openwam-smoke-1 \
    --repo /mnt_moer/keen/S5000-zero3-reproduction \
    --out-root /mnt_moer/keen/opt-runs --runner run_rank_opt.sh
```

退出码：`0` 复现到崩溃（bug 存在且可复现）/ `2` N 次都没复现 / `1` 参数或环境错误。

## 为什么"快速"

- `--mode live` 用 `ZERO_REPRO_WARMUP=0 ZERO_REPRO_MEASURED=1`，崩溃都发生在初始化/首步，单次约 2–4 分钟；
- 历史崩溃率 7/80 ≈ **9%**，6 次尝试的复现概率约 43%；要更高概率就把 `--attempts` 加大（每次 +2–4 分钟）；
- 分类器模式是**纯文本判定**（<1 s），可在 CI 里对历史日志做回归。

## 测出来的两个坑

1. 签名优先级：`terminate called after throwing` 会同时匹配 `MCCL error` 场景，所以分类顺序必须
   **DistStore → MUSA error → MCCL error → SIGSEGV → SIGABRT**，否则会把通信 watchdog abort 归成普通 abort；
2. trace 的 `exit.json` 在**运行目录顶层**（`<TAG>/exit.json`），普通训练在 `<TAG>/z3/node0/exit.json`，
   判定脚本两种位置都要找。

# round_start.py —— 每轮读取凭证

## 解决什么问题

长上下文里，agent 常常「第一轮读了契约，后面靠记忆」，结果规则逐步漂移（本项目实测：子 agent 在第 2、3 轮
承认没有重读规则文件）。只在文档里写「每轮请重读」无法验证；这个工具让「读了没有」变成**可复算的证据**。

## 用法

```bash
# 每轮开始执行一次（在本机工作区根目录）
python3 openwam-repo/tools/round_start.py --round 12 --prompt PROMPT.md --goal GOAL.md
```

输出：

```
[round 12] rules=a5d8e239 prompt=PROMPT.md goal=GOAL.md
checklist: 11 items (echo the verdicts, not the text)
  1. 数据源只用性能文件（每步最慢 rank、计时步取中位）；trace 只用于归因
  ...
```

规则要求：把首行的 `[round N] rules=<hash8>` 写进**本轮回复第一行**。

## 为什么能验证

- `rules=` 是 `PROMPT.md` + `GOAL.md` 内容的 sha256 前 8 位；
- 规则文件哪怕改一个字，hash 就变（实测：追加一行注释 → `a5d8e239` 变 `db4c7059`）；
- 所以：**回复里的 hash ≠ 当前文件 hash = 没重读（或在拿旧版本回复）**，任何人重跑一次工具即可判定；
- 缺收据 = 本轮自检不合格，结论作废重来。

## 边界

- 只读文件、只打印，不改任何状态；不联网、不接触凭据；
- 默认路径按仓库位置推断（`tools/` 上两级），也可用 `--prompt/--goal` 指定；
- 清单条目直接从 `PROMPT.md` 的 `- [ ]` 提取，规则与文档永远同源。

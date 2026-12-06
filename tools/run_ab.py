#!/usr/bin/env python3
"""Run an A/B/A comparison of two launcher configs on the two-pod rig.

The launcher scripts (``run_rank_*.sh``) and their env files (``opt_env_*.sh``)
live on the shared ``/mnt_moer/keen/opt-runs`` volume; this driver only
orchestrates them through ``kubectl`` so a comparison can be reproduced without
hand-typed commands.

What it fixes (both were observed on 2026-12-06):

* a stale ``backend_entry`` process from a failed or timed-out run keeps the
  port/shared memory busy, so the *next* run dies during startup.  Every attempt
  therefore waits until both pods report zero ``backend_entry`` processes;
* a run counts as successful only when every rank wrote ``cuda_steps_r*.json``
  (16 files for 2x8 cards); anything else is retried after a cleanup.

Judgement follows the measurement rules in ``OPTIMIZATION.md`` §6.6:
the variant must be below the *smaller* of the two controls, and the two
controls must be within ``2 x --noise-ms`` of each other (otherwise the window
was drifting and the result is reported as inconclusive).

Example (run from the jump host, which owns the kubectl context)::

    tools/run_ab.py aba \
        --control-runner run_rank_11sw.sh \
        --variant-runner run_rank_p11.sh \
        --port-base 30100 --noise-ms 25
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import List, Optional

# Executed inside the pod: collects per-rank step times and the rank-0 loss and
# grad-norm series, so the driver never needs the shared volume mounted locally.
POD_COLLECT = r"""
import glob, json, sys
out = sys.argv[1]
ranks, loss, gn = {}, {}, {}
for f in glob.glob(out + "/z3/node*/cuda_steps_r*.json"):
    d = json.load(open(f)); ranks[d["rank"]] = d["gpu_update_intervals_ms"]
for f in glob.glob(out + "/z3/node*/losses_r*.json"):
    loss[int(f.rsplit("_r", 1)[1].split(".")[0])] = json.load(open(f))
for f in glob.glob(out + "/z3/node*/grad_norms_r*.json"):
    gn[int(f.rsplit("_r", 1)[1].split(".")[0])] = json.load(open(f))
if not ranks:
    print(json.dumps({"ok": False})); raise SystemExit
n = min(len(v) for v in ranks.values())
steps = [max(ranks[r][i] for r in ranks) for i in range(n)]
print(json.dumps({"ok": True, "ranks": len(ranks), "steps": steps,
                  "loss": loss.get(0), "grad_norm": gn.get(0)}))
"""


@dataclass
class RunResult:
    tag: str
    steps: List[float]
    ranks: int
    loss: Optional[List[float]]
    grad_norm: Optional[List[float]]

    def p50(self, warmup: int) -> float:
        measured = self.steps[warmup:] or self.steps
        ordered = sorted(measured)
        mid = len(ordered) // 2
        return ordered[mid] if len(ordered) % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])


class Rig:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args

    def kubectl(self, pod: str, script: str, stdin: bool = False) -> subprocess.CompletedProcess:
        cmd = ["kubectl", "exec"]
        if stdin:
            cmd.append("-i")
        cmd += ["-n", self.args.namespace, pod, "--", "bash", "-lc", script]
        return subprocess.run(cmd, input="" if stdin else None, text=True,
                              capture_output=True, check=False)

    def ready(self, pod: str) -> bool:
        out = self.kubectl(pod, "ps -eo cmd | grep -c 'backend_entr[y]' || true")
        return out.stdout.strip() in ("0", "")

    def wait_idle(self) -> None:
        for _ in range(self.args.idle_checks):
            if all(self.ready(p) for p in self.args.pods):
                return
            time.sleep(self.args.poll_s)
        for pod in self.args.pods:
            self.kubectl(pod, "pkill -9 -f S5000-zero3-repro 2>/dev/null; true")
        time.sleep(self.args.poll_s)

    def launch(self, tag: str, runner: str, port: int) -> None:
        out = f"{self.args.out_root}/{tag}"
        self.kubectl(self.args.pods[0], f"rm -rf {shlex.quote(out)}")
        for index, pod in enumerate(self.args.pods):
            script = (f"cd {self.args.repo} && nohup bash {self.args.out_root}/{runner} "
                      f"{index} {out}/z3/node{index} {port} "
                      f"> {self.args.out_root}/{tag}-node{index}.log 2>&1 &")
            self.kubectl(pod, script)
            if index == 0:
                time.sleep(self.args.launch_gap_s)

    def wait_output(self, tag: str) -> None:
        path = f"{self.args.out_root}/{tag}/z3/node0/exit.json"
        for _ in range(self.args.wait_checks):
            if self.kubectl(self.args.pods[0], f"test -f {shlex.quote(path)}").returncode == 0:
                time.sleep(self.args.settle_s)
                return
            time.sleep(self.args.poll_s)

    def collect(self, tag: str) -> Optional[RunResult]:
        out = f"{self.args.out_root}/{tag}"
        done = self.kubectl(self.args.pods[0], f"cd {self.args.repo} && ./.venv-openwam/bin/python - {shlex.quote(out)}", stdin=True)
        payload = None
        for line in done.stdout.splitlines():
            line = line.strip()
            if line.startswith("{"):
                payload = line
        if payload is None:
            return None
        data = json.loads(payload)
        if not data.get("ok"):
            return None
        return RunResult(tag=tag, steps=data["steps"], ranks=data["ranks"],
                         loss=data.get("loss"), grad_norm=data.get("grad_norm"))

    def run_tag(self, tag: str, runner: str, port: int) -> Optional[RunResult]:
        for attempt in range(1, self.args.attempts + 1):
            self.wait_idle()
            self.launch(tag, runner, port + attempt)
            self.wait_output(tag)
            result = self.collect(tag)
            if result is not None and result.ranks >= self.args.expect_ranks:
                print(f"[ok] {tag} attempt {attempt}: ranks={result.ranks}", file=sys.stderr)
                return result
            print(f"[retry] {tag} attempt {attempt} produced no usable output", file=sys.stderr)
            time.sleep(self.args.poll_s)
        return None


def summarise(label: str, result: Optional[RunResult], warmup: int) -> str:
    if result is None:
        return f"{label}: n/a"
    return f"{label}: P50={result.p50(warmup):.1f} ms (ranks={result.ranks}, steps={len(result.steps)})"


def compare_numeric(a: RunResult, b: RunResult) -> str:
    if not a.loss or not b.loss:
        return "loss/grad_norm: n/a"
    loss_delta = max(abs(x - y) for x, y in zip(a.loss, b.loss))
    loss_rel = max(abs(x - y) / max(abs(x), 1e-9) for x, y in zip(a.loss, b.loss))
    line = f"loss: max|d|={loss_delta:.3e} (rel {loss_rel:.4%})"
    if a.grad_norm and b.grad_norm:
        diff = sum(1 for x, y in zip(a.grad_norm, b.grad_norm) if x != y)
        worst = max(abs(x - y) for x, y in zip(a.grad_norm, b.grad_norm))
        line += f"; grad_norm: max|d|={worst:.5f} ({diff}/{len(a.grad_norm)} steps differ)"
    return line


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["run", "aba"])
    parser.add_argument("--namespace", default="his-test")
    parser.add_argument("--pods", nargs=2, default=["openwam-smoke-0", "openwam-smoke-1"])
    parser.add_argument("--repo", default="/mnt_moer/keen/S5000-zero3-reproduction")
    parser.add_argument("--out-root", default="/mnt_moer/keen/opt-runs")
    parser.add_argument("--tag", default="ab")
    parser.add_argument("--runner", help="mode=run: launcher script under --out-root")
    parser.add_argument("--control-runner", help="mode=aba: control launcher script")
    parser.add_argument("--variant-runner", help="mode=aba: variant launcher script")
    parser.add_argument("--port-base", type=int, default=30100)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--noise-ms", type=float, default=25.0)
    parser.add_argument("--expect-ranks", type=int, default=16)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--poll-s", type=float, default=15.0)
    parser.add_argument("--settle-s", type=float, default=18.0)
    parser.add_argument("--launch-gap-s", type=float, default=24.0)
    parser.add_argument("--idle-checks", type=int, default=12)
    parser.add_argument("--wait-checks", type=int, default=40)
    args = parser.parse_args(argv)
    rig = Rig(args)

    if args.mode == "run":
        if not args.runner:
            parser.error("--runner is required for mode=run")
        result = rig.run_tag(args.tag, args.runner, args.port_base)
        print(summarise(args.tag, result, args.warmup))
        return 0 if result else 1

    if not (args.control_runner and args.variant_runner):
        parser.error("--control-runner and --variant-runner are required for mode=aba")
    control_a = rig.run_tag(f"{args.tag}A1", args.control_runner, args.port_base)
    variant = rig.run_tag(f"{args.tag}B", args.variant_runner, args.port_base + 10)
    control_b = rig.run_tag(f"{args.tag}A2", args.control_runner, args.port_base + 20)

    print(summarise("control A1", control_a, args.warmup))
    print(summarise("variant  B ", variant, args.warmup))
    print(summarise("control A2", control_b, args.warmup))
    if not (control_a and variant and control_b):
        print("verdict: incomplete (a run failed after retries)")
        return 1

    low = min(control_a.p50(args.warmup), control_b.p50(args.warmup))
    spread = abs(control_a.p50(args.warmup) - control_b.p50(args.warmup))
    print(f"control spread: {spread:.1f} ms (limit {2 * args.noise_ms:.1f})")
    print(compare_numeric(control_a, variant))
    if spread > 2 * args.noise_ms:
        print("verdict: inconclusive - window drifted, re-run in a quieter window")
        return 2
    if variant.p50(args.warmup) < low:
        print(f"verdict: variant wins by {low - variant.p50(args.warmup):.1f} ms")
        return 0
    print(f"verdict: variant does not beat the smaller control (needs < {low:.1f} ms)")
    return 3


if __name__ == "__main__":
    raise SystemExit(main())

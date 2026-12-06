#!/usr/bin/env python3
"""Fast, reusable repro/classifier for the launcher's "exit code 1" failures.

Background (2026-12-05/06): runs and traces intermittently died with the outer
launcher returning ``{"returncode": 1}``.  Every observed case had one of these
signatures:

* a worker died with ``Signal 11 (SIGSEGV)`` (torchrun exitcode ``-11``),
* a worker died with ``SIGABRT`` (``-6``) after ``RuntimeError: MUSA error: unknown error``,
* the process-group watchdog aborted with ``MCCL error: unhandled system error``,
* a trace never started because the other node did not join the TCPStore
  (``DistStoreError: Timed out after 901 seconds ... 1/2 clients joined``).

The first three are the *same class of environment/runtime crash*: the process
dies before the first measured step, so ``cuda_steps_r*.json`` is never written.
The TCPStore timeout is a different class (a consequence of one side being
killed/timing out), and must be reported separately.

Two modes:

* default (``--mode fixtures``, <1s, no cluster): unit-tests the classifier
  against real log snippets captured from the failing runs;
* ``--mode live``: drives the two-pod rig for N short attempts and reports how
  many crashed with which signature.  Exits ``0`` when the crash is reproduced
  (the bug is present), ``2`` when no crash was observed in N attempts.

Examples::

    python3 tests/test_crash_repro.py                     # fixtures only
    python3 tests/test_crash_repro.py --mode live --attempts 6 \\
        --pods openwam-smoke-0 openwam-smoke-1 --out-root /mnt_moer/keen/opt-runs \\
        --runner run_rank_opt.sh --repo /mnt_moer/keen/S5000-zero3-reproduction
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

OK = "ok"
SIGSEGV = "sigsegv"
SIGABRT = "sigabrt"
MUSA_ERROR = "musa_error"
MCCL_ERROR = "mccl_error"
DISTSTORE = "diststore_timeout"
KILLED = "killed"
UNKNOWN = "unknown"

# order matters: most specific root cause first, generic abort last
SIGNATURES = (
    (re.compile(r"DistStoreError: Timed out after \d+ seconds"), DISTSTORE),
    (re.compile(r"(RuntimeError|Error):\s*MUSA error:\s*unknown error"), MUSA_ERROR),
    (re.compile(r"MCCL error:\s*unhandled system error"), MCCL_ERROR),
    (re.compile(r"Signal \d+ \(SIGSEGV\)"), SIGSEGV),
    (re.compile(r"Signal \d+ \(SIGABRT\)|terminate called after throwing"), SIGABRT),
)


def classify_text(text: str, returncode: int | None = None) -> str:
    """Map a launcher log (and/or outer returncode) to one signature."""
    if returncode == -9:
        return KILLED
    for pattern, name in SIGNATURES:
        if pattern.search(text):
            return name
    if returncode == 0:
        return OK
    return UNKNOWN


def classify_run(run_dir: Path) -> str:
    """Classify a finished run directory (``<TAG>/z3/node0/...`` or trace dir)."""
    candidates = sorted(run_dir.glob("exit.json")) + sorted(run_dir.glob("z3/node*/exit.json"))
    exit_json = candidates[0] if candidates else None
    code = None
    if exit_json and exit_json.is_file():
        try:
            code = json.loads(exit_json.read_text()).get("returncode")
        except json.JSONDecodeError:
            code = None
    logs = list(run_dir.glob("*.log")) + list(run_dir.glob("z3/node*/*.log"))
    text = "\n".join(p.read_text(errors="ignore") for p in logs)
    return classify_text(text, code)


# ---------------------------------------------------------------- fixtures mode
FIXTURES = [
    (
        "sigsegv",
        "traceback : Signal 11 (SIGSEGV) received by PID 28109\n"
        "exitcode  : -11 (pid: 28109)\n",
        1,
        SIGSEGV,
    ),
    (
        "musa_unknown",
        "[default5]:RuntimeError: MUSA error: unknown error\n"
        "[default1]:RuntimeError: MUSA error: unknown error\n",
        1,
        MUSA_ERROR,
    ),
    (
        "mccl_watchdog",
        "[default0]:terminate called after throwing an instance of 'c10::DistBackendError'\n"
        "[default0]:  what():  Process group watchdog thread terminated with exception: "
        "MCCL error: unhandled system error\n",
        1,
        MCCL_ERROR,
    ),
    (
        "diststore",
        "torch.distributed.DistStoreError: Timed out after 901 seconds waiting for clients. "
        "1/2 clients joined.\n",
        1,
        DISTSTORE,
    ),
    ("clean", "step done\n", 0, OK),
    ("killed", "", -9, KILLED),
    ("mystery", "boom\n", 1, UNKNOWN),
]


def test_classifier_fixtures() -> None:
    for name, text, code, expected in FIXTURES:
        got = classify_text(text, code)
        assert got == expected, f"{name}: expected {expected}, got {got}"


def test_crash_class_is_shared() -> None:
    """The three worker-crash signatures must not be conflated with the TCPStore one."""
    workers = {classify_text(t, c) for _, t, c, _ in FIXTURES if c == 1 and "DistStore" not in t}
    assert DISTSTORE not in workers
    assert workers & {SIGSEGV, MUSA_ERROR, MCCL_ERROR, SIGABRT}


# ------------------------------------------------------------------ live mode
def _sh(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=False, **kw)


def live_attempt(args: argparse.Namespace, tag: str, port: int) -> str:
    out = f"{args.out_root}/{tag}"
    kubectl = ["kubectl", "exec", "-n", args.namespace]
    _sh(kubectl + [args.pods[0], "--", "bash", "-lc", f"rm -rf {out}"])
    for index, pod in enumerate(args.pods):
        script = (
            f"cd {args.repo} && ZERO_REPRO_WARMUP={args.warmup} "
            f"ZERO_REPRO_MEASURED={args.measured} nohup bash {args.out_root}/{args.runner} "
            f"{index} {out}/z3/node{index} {port} > {out}-node{index}.log 2>&1 &"
        )
        _sh(kubectl + [pod, "--", "bash", "-lc", script])
        if index == 0:
            time.sleep(args.launch_gap_s)
    exit_path = f"{out}/z3/node0/exit.json"
    for _ in range(args.wait_checks):
        if _sh(kubectl + [args.pods[0], "--", "bash", "-lc", f"test -f {exit_path}"]).returncode == 0:
            time.sleep(args.settle_s)
            break
        time.sleep(args.poll_s)
    local_tmp = Path(args.workdir) / tag
    local_tmp.mkdir(parents=True, exist_ok=True)
    code = None
    raw = _sh(kubectl + [args.pods[0], "--", "bash", "-lc", f"cat {exit_path} 2>/dev/null"]).stdout
    try:
        code = json.loads(raw).get("returncode")
    except (json.JSONDecodeError, TypeError):
        pass
    log = _sh(kubectl + [args.pods[0], "--", "bash", "-lc",
                         f"cat {out}/z3/node0/launcher.log 2>/dev/null"]).stdout
    (local_tmp / "launcher.log").write_text(log)
    (local_tmp / "exit.json").write_text(raw)
    return classify_text(log, code)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["fixtures", "live"], default="fixtures")
    parser.add_argument("--attempts", type=int, default=6)
    parser.add_argument("--namespace", default="his-test")
    parser.add_argument("--pods", nargs=2, default=["openwam-smoke-0", "openwam-smoke-1"])
    parser.add_argument("--repo", default="/mnt_moer/keen/S5000-zero3-reproduction")
    parser.add_argument("--out-root", default="/mnt_moer/keen/opt-runs")
    parser.add_argument("--runner", default="run_rank_opt.sh")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--measured", type=int, default=1)
    parser.add_argument("--port-base", type=int, default=31000)
    parser.add_argument("--workdir", default="/tmp/crash-repro")
    parser.add_argument("--poll-s", type=float, default=15.0)
    parser.add_argument("--settle-s", type=float, default=10.0)
    parser.add_argument("--launch-gap-s", type=float, default=24.0)
    parser.add_argument("--wait-checks", type=int, default=30)
    args = parser.parse_args(argv)

    if args.mode == "fixtures":
        test_classifier_fixtures()
        test_crash_class_is_shared()
        print("fixtures: classifier OK (7 signatures)")
        return 0

    seen: dict[str, int] = {}
    for attempt in range(1, args.attempts + 1):
        tag = f"crash{attempt}"
        result = live_attempt(args, tag, args.port_base + attempt)
        seen[result] = seen.get(result, 0) + 1
        print(f"attempt {attempt}/{args.attempts}: {tag} -> {result}")
        if result != OK:
            print("\nREPRODUCED: launcher crashed before writing step data")
            print(json.dumps(seen, ensure_ascii=False))
            return 0
    print(f"\nNOT REPRODUCED in {args.attempts} attempts: {json.dumps(seen, ensure_ascii=False)}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

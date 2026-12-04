"""双机 16 卡 OpenWAM 训练 + 单步 torch.profiler trace（全参数）。

与复现包的区别：
  - 默认 3 个预热步 + 4 个计时步（共 7 次优化器更新）。第 3 步开始时启动
    profiler、结束后停止，因此这一被采样的步落在预热窗口内，不会污染计时窗口；
  - profiler 全参数打开：CPU+MUSA activities、record_shapes、profile_memory、
    with_stack、with_modules、with_flops，并启用 profiler 的 verbose 实验选项；
  - 仅 rank 0 采集，trace 与 key_averages 文本写到 --output 目录。

trace 只用于诊断。计时是否正常，用同一份输出里的 cuda_steps_r*.json 与
复现包的 2/4 窗口结果对比即可。

用法（两台机器各一条，输出目录必须不存在）：

  python tools/profile_trace.py --rank 0 --stage 3 --master <RANK0_IP> \
    --gpu-ids bench/gpu-ids-node0.json --output out-profile/trace/z3/node0
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import textwrap
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "runtime/source"
TOOLS = ROOT / "tools"
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(ROOT))

import repro  # noqa: E402
from model_benchmarks_20261012.adapters.contract import RunSpec  # noqa: E402
from model_benchmarks_20261012.adapters.replay import make_plan, validate_plan  # noqa: E402

HOOK = """
import os

_TRACE_RANK = os.environ.get("RANK")
_TRACE_OUT = os.environ.get("TRACE_OUT")
if _TRACE_RANK == "0" and _TRACE_OUT:
    import torch
    import deepspeed

    _orig_step = deepspeed.DeepSpeedEngine.step
    _state = {"calls": 0, "prof": None}

    def _start_profiler():
        options = dict(
            activities=list(torch.profiler.supported_activities()),
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
            with_modules=True,
            with_flops=True,
        )
        try:
            options["experimental_config"] = torch._C._profiler._ExperimentalConfig(verbose=True)
        except Exception:
            pass
        try:
            return torch.profiler.profile(**options)
        except TypeError:
            for key in ("with_flops", "with_modules", "experimental_config"):
                options.pop(key, None)
            return torch.profiler.profile(**options)

    def _step(self, *args, **kwargs):
        calls = _state["calls"]
        if calls == 2 and _state["prof"] is None:
            torch.cuda.synchronize()
            prof = _start_profiler()
            prof.start()
            _state["prof"] = prof
        result = _orig_step(self, *args, **kwargs)
        if _state["prof"] is not None and calls == 2:
            torch.cuda.synchronize()
            prof = _state["prof"]
            prof.stop()
            os.makedirs(_TRACE_OUT, exist_ok=True)
            prof.export_chrome_trace(
                os.path.join(_TRACE_OUT, "openwam_trace_r%s.json" % _TRACE_RANK)
            )
            with open(
                os.path.join(_TRACE_OUT, "openwam_trace_key_averages_r%s.txt" % _TRACE_RANK), "w"
            ) as handle:
                handle.write(
                    prof.key_averages(group_by_input_shape=True).table(
                        sort_by="self_device_time_total", row_limit=200
                    )
                )
        _state["calls"] = calls + 1
        return result

    deepspeed.DeepSpeedEngine.step = _step
"""


def build_plan(stage, warmup, measured):
    engine = repro.REFERENCE["openwam"][str(stage)]["engine"]
    spec = RunSpec("openwam", "train", 2, 8, 4, 1234, warmup, measured, engine=engine)
    pool = json.loads((ROOT / "cases" / "openwam" / "replay_pool.json").read_text().replace("@ROOT@", str(ROOT)))
    plan = make_plan(spec, pool)
    validate_plan(plan, spec)
    return spec, plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rank", type=int, required=True, help="本节点 node rank，0 或 1")
    parser.add_argument("--stage", type=int, default=3, choices=(2, 3))
    parser.add_argument("--master", required=True, help="rank 0 的私网地址")
    parser.add_argument("--interface", default="bond0")
    parser.add_argument("--hca", default="=mlx5_1,mlx5_0,mlx5_4,mlx5_5,mlx5_7,mlx5_6,mlx5_8,mlx5_11")
    parser.add_argument("--gid-index", type=int, default=3)
    parser.add_argument("--port", type=int, default=29670)
    parser.add_argument("--nodes", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=3, help="预热步数；第 3 步被采样，默认 3 保证它在预热窗口内")
    parser.add_argument("--measured", type=int, default=4)
    parser.add_argument("--gpu-ids", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True, help="本次运行的输出目录，必须不存在")
    args = parser.parse_args(argv)

    spec, plan = build_plan(args.stage, args.warmup, args.measured)
    repro.check_inputs("openwam", plan)

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.environ["MATCHED_OUTPUT"] = str(out)
    ids = repro.check_runtime("openwam", args.gpu_ids)
    identities = out / "local_gpu_ids.json"
    replay = out / "batch_replay.json"
    config = out / "data_config.yaml"
    repro.write_json(identities, ids)
    repro.write_json(replay, plan)
    template = (ROOT / "cases" / "openwam" / "data_config.yaml").read_text()
    config.write_text(template.replace("@ROOT@", str(ROOT)))
    repro.write_json(
        out / "run_request.json",
        {"model": "openwam", "stage": args.stage, "rank": args.rank, "batch": 8,
         "engine": spec.engine, "profile": False, "warmup": args.warmup, "measured": args.measured,
         "data_config_sha256": sha256(config.read_bytes()).hexdigest()},
    )

    hook_dir = Path(tempfile.mkdtemp(prefix="openwam-trace-hook-"))
    (hook_dir / "sitecustomize.py").write_text(textwrap.dedent(HOOK))

    env = {k: v for k, v in os.environ.items() if not k.startswith(("NCCL_", "MCCL_", "NEW_MODEL_"))}
    env.update(
        PYTHONPATH=os.pathsep.join((str(hook_dir), str(TOOLS), str(SOURCE))),
        PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false", WANDB_DISABLED="true", WANDB_MODE="disabled",
        CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7", MUSA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
        NNODES=str(args.nodes),
        MATCHED_BACKEND="musa", MATCHED_ROOT=str(ROOT), MATCHED_OUTPUT=str(out),
        MATCHED_STEPS=str(args.warmup + args.measured),
        NEW_MODEL_SHORT_VALIDATION="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        ZERO_REPRO_GPU_IDENTITIES=str(identities), ZERO_REPRO_PROFILE="0",
        MCCL_SOCKET_IFNAME=args.interface, GLOO_SOCKET_IFNAME=args.interface, MCCL_IB_DISABLE="0",
        MCCL_IB_HCA=args.hca, MCCL_IB_GID_INDEX=str(args.gid_index), MCCL_NET_SHARED_BUFFERS="0",
        MCCL_CROSS_NIC="1", MCCL_DEBUG="INFO", MCCL_DEBUG_FILE=str(out / "comm.%h.%p.log"),
        TRACE_OUT=str(out),
    )
    command = [
        sys.executable, "-m", "torch.distributed.run", f"--nnodes={args.nodes}", "--nproc-per-node=8",
        f"--node-rank={args.rank}", f"--master-addr={args.master}", f"--master-port={args.port}",
        "--log-dir", str(out / "torchrun_logs"), "--redirects", "3", "--tee", "3",
        str(TOOLS / "backend_entry.py"), "--module", "model_benchmarks_20261012.adapters.runner", "--",
        "--model", "openwam", "--mode", "train", "--config", str(config), "--checkpoint",
        str(ROOT / "runtime/models/openwam/initialization"), "--random-init", "--replay-plan",
        str(replay), "--output-dir", str(out), "--batch-size", "8", "--workers", "4",
        "--nodes", str(args.nodes), "--node-rank", str(args.rank),
        "--warmup", str(args.warmup), "--measured", str(args.measured), "--seed", "1234",
        "--engine", spec.engine, "--mfu-samples", "0", "--timing-only",
    ]
    print(f"openwam ZeRO-{args.stage} rank {args.rank} logs to {out / 'launcher.log'}", flush=True)
    with (out / "launcher.log").open("w") as log:
        rc = subprocess.run(command, cwd=SOURCE, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    repro.write_json(out / "exit.json", {"returncode": rc})
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

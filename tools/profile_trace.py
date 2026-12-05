"""
双机 16 卡 OpenWAM 训练 + 单步 torch.profiler trace。

与复现包的区别：
  - 默认 4 个预热步 + 4 个计时步（共 8 次优化器更新）：第 3 步采样，
    profiler 周期结束时的收尾停顿（实测约 60 s）落在第 4 步（预热），
    因此 4 个计时步仍是干净步时；
  - 采样窗口是 runner 的 `Phase("cpu_step")`（取数 + H2D + 前向 + 反向 + 更新），
    与 cuda_steps_r*.json 的计时口径一致，因此 trace 跨度可与步时直接对比；
  - 写法对齐 profile_train.py 示例：torch.profiler.schedule(wait=2, warmup=0,
    active=1, repeat=1) 跳 2 步、只采第 3 步，每个 cpu_step 结束调用
    profiler.step()，并用 record_function 标注各 phase；
  - activities 强制要求 ProfilerActivity.MUSA（缺了直接报错）；record_shapes、
    with_stack、with_modules、with_flops、verbose 实验选项默认开；
    profile_memory 默认关（用 --profile-memory 打开，会记录显存分配/释放事件）；
  - 仅 global rank 0 采集；trace 与 key_averages 文本写到 --output 目录；
    导出放在进程退出时执行（全迭代 + 全量 stack 的 trace 是 GB 级）。

注意：trace 里只有 rank 0 自己的耗时，不是 16 个 rank 的最慢值；验收口径的
"每步最慢 rank" 仍要从各 rank 的 cuda_steps_r*.json 取 max。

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

HOOK = r"""
import atexit
import os

_TRACE_RANK = os.environ.get("RANK")
_TRACE_OUT = os.environ.get("TRACE_OUT")
_TRACE_SCOPE = os.environ.get("TRACE_SCOPE", "step")
_TRACE_PROFILE_MEMORY = os.environ.get("TRACE_PROFILE_MEMORY", "0") == "1"
_TRACE_WITH_MODULES = os.environ.get("TRACE_WITH_MODULES", "0") == "1"
_TRACE_WITH_STACK = os.environ.get("TRACE_WITH_STACK", "1") == "1"
_TRACE_RECORD_SHAPES = os.environ.get("TRACE_RECORD_SHAPES", "1") == "1"
_TRACE_WITH_FLOPS = os.environ.get("TRACE_WITH_FLOPS", "0") == "1"
_TRACE_WINDOW = os.environ.get("TRACE_WINDOW", "step")

if _TRACE_RANK == "0" and _TRACE_OUT:
    # 按 torch_musa 优化文档与 profile_train.py 示例：torch_musa 必须早于 torch.profiler。
    import torch
    import torch_musa  # noqa: F401
    from model_benchmarks_20261012.adapters.instrumentation import Phase

    _state = {"cm": None, "prof": None, "ready": False, "pid": os.getpid()}

    def _activities():
        musa = getattr(torch.profiler.ProfilerActivity, "MUSA", None)
        if musa is None:
            raise RuntimeError(
                "torch.profiler.ProfilerActivity.MUSA is unavailable; "
                "import torch_musa before torch.profiler")
        return [torch.profiler.ProfilerActivity.CPU, musa]

    def _experimental_config():
        profiler_c = getattr(getattr(torch, "_C", None), "_profiler", None)
        config_cls = getattr(profiler_c, "_ExperimentalConfig", None)
        if config_cls is None:
            return None
        try:
            return config_cls(verbose=True)
        except TypeError:
            return config_cls()

    def _on_trace_ready(prof):
        # schedule 结束的那一步会触发这里；真正写盘放到 _exit 里做，
        # 避免在 prof.step() 内部重入 profiler 上下文。
        _state["prof"] = prof
        _state["ready"] = True

    def _export(reason):
        # 在 profiler 窗口结束、进程退出之前写盘。
        # 之前把导出放在 atexit：那时 CUDA/MUSA 分配器已经在析构（日志里能看到
        # AllocatorConfig 警告），带 stack 的大 trace 导出会在这一步 SIGSEGV，
        # 导致整次运行在收尾时挂掉、trace 也拿不到。现在窗口一结束就停 profiler
        # 并导出，且先写体积小、定位热点最关键的文本产物。
        import json as _json
        import time as _time
        if _state.get("exported") or not _state["ready"] or _state["prof"] is None:
            return
        _state["exported"] = True
        started = _time.monotonic()
        prof = _state["prof"]
        try:
            os.makedirs(_TRACE_OUT, exist_ok=True)
        except Exception:
            return
        cm = _state["cm"]
        if cm is not None:
            try:
                cm.__exit__(None, None, None)
            except Exception:
                pass
        stacks_ok = False
        for metric in ("self_device_time_total", "self_musa_time_total", "self_cpu_time_total"):
            try:
                prof.export_stacks(os.path.join(_TRACE_OUT, "openwam_stacks_r0.txt"), metric)
                stacks_ok = True
                break
            except Exception:
                continue
        sort_by = "self_device_time_total"
        for candidate in ("self_device_time_total", "self_musa_time_total", "self_cpu_time_total"):
            try:
                prof.key_averages().table(sort_by=candidate, row_limit=1)
                sort_by = candidate
                break
            except Exception:
                continue
        try:
            with open(os.path.join(_TRACE_OUT, "openwam_trace_key_averages_r0.txt"), "w") as handle:
                handle.write(prof.key_averages(group_by_input_shape=True).table(
                    sort_by=sort_by, row_limit=200))
                handle.write("\n\n== group_by_stack_n=5 ==\n")
                handle.write(prof.key_averages(group_by_stack_n=5).table(
                    sort_by=sort_by, row_limit=50))
        except Exception as exc:
            with open(os.path.join(_TRACE_OUT, "trace_export_error.txt"), "a") as handle:
                handle.write("key_averages: " + repr(exc) + "\n")
        # stack 粒度的 Chrome JSON 会到 GB 级（实测 7 GB 仍未写完），默认不开；
        # 不带 stack 的普通 trace 默认仍然导出，保持原有行为。
        chrome_default = "0" if _TRACE_WITH_STACK else "1"
        chrome = os.environ.get("TRACE_CHROME", chrome_default) == "1"
        if chrome:
            try:
                prof.export_chrome_trace(os.path.join(_TRACE_OUT, "openwam_trace_r0.json"))
            except Exception as exc:
                with open(os.path.join(_TRACE_OUT, "trace_export_error.txt"), "a") as handle:
                    handle.write("chrome_trace: " + repr(exc) + "\n")
        try:
            with open(os.path.join(_TRACE_OUT, "trace_export_meta.json"), "w") as handle:
                _json.dump({"reason": reason, "seconds": round(_time.monotonic() - started, 1),
                            "stacks": stacks_ok, "chrome_trace": chrome,
                            "with_stack": _TRACE_WITH_STACK, "window": _TRACE_WINDOW}, handle)
        except Exception:
            pass
        # 导出完立刻释放 profiler 缓冲（带 stack 时 rank0 会多占 20+ GB）。
        # 不释放的话 rank0 带着这块内存继续跑后续 step 会明显变慢，其它 rank
        # 会在下一个 collective 上一直等，最终超时 abort（实测导出后约 4 分钟）。
        _state["prof"] = None
        _state["cm"] = None
        try:
            import gc as _gc
            del prof
            _gc.collect()
        except Exception:
            pass

    def _atexit_guard():
        # 兜底：正常路径已经在窗口结束时导出；如果没导出，只写一个标记，
        # 不在解释器退出阶段碰 profiler（那正是之前 SIGSEGV 的地方）。
        # 只有“本进程确实开过 profiler 但没导出”才写标记：
        # - DataLoader 会 fork 出带同一 atexit 的子进程（pid 不同）；
        # - 某些子进程会以同样的 RANK/PYTHONPATH 重新解释器（新 pid、同样 RANK=0）；
        # 这两种情况都没有 _state["cm"]，写标记只会制造误导。
        if _state.get("exported") or _state.get("cm") is None:
            return
        try:
            with open(os.path.join(_TRACE_OUT, "trace_export_error.txt"), "w") as handle:
                handle.write("export never ran; profiler buffer dropped at interpreter exit\n")
        except Exception:
            pass

    atexit.register(_atexit_guard)

    def _start():
        profiler = torch.profiler.profile(
            activities=_activities(),
            # 与示例相同：wait->warmup->active 循环，wait=2 跳过前 2 步，
            # active=1 只采第 3 步，repeat=1。
            schedule=torch.profiler.schedule(wait=2, warmup=0, active=1, repeat=1),
            on_trace_ready=_on_trace_ready,
            record_shapes=_TRACE_RECORD_SHAPES,
            profile_memory=_TRACE_PROFILE_MEMORY,
            with_stack=_TRACE_WITH_STACK,
            with_modules=_TRACE_WITH_MODULES,
            with_flops=_TRACE_WITH_FLOPS,
            experimental_config=_experimental_config(),
        )
        prof = profiler.__enter__()
        _state["cm"], _state["prof"] = profiler, prof
        return prof

    if _TRACE_SCOPE == "step":
        # window=step：窗口 = runner 的 cpu_step（取数 + H2D + 前向 + 反向 + 更新），
        # 与 cuda_steps 的计时口径一致；每步末尾 profiler.step() 推进 schedule。
        # window=compute：窗口 = cpu_forward 进入 → cpu_step 退出（前向+反向+更新），
        # 不含取数，stack 事件少，对步时的扰动最小。
        _orig_enter, _orig_exit = Phase.__enter__, Phase.__exit__

        def _enter(self):
            if (_state["cm"] is None and _TRACE_WINDOW == "step"
                    and getattr(self, "phase", None) == "cpu_step"
                    and getattr(self, "step", None) == 0):
                torch.cuda.synchronize()
                _start()
            result = _orig_enter(self)
            if (_state["cm"] is None and _TRACE_WINDOW == "compute"
                    and getattr(self, "phase", None) == "cpu_forward"
                    and getattr(self, "step", None) == 2):
                torch.cuda.synchronize()
                profiler = torch.profiler.profile(
                    activities=_activities(),
                    on_trace_ready=None,
                    record_shapes=_TRACE_RECORD_SHAPES,
                    profile_memory=_TRACE_PROFILE_MEMORY,
                    with_stack=_TRACE_WITH_STACK,
                    with_modules=_TRACE_WITH_MODULES,
                    with_flops=_TRACE_WITH_FLOPS,
                    experimental_config=_experimental_config(),
                )
                prof = profiler.__enter__()
                _state["cm"], _state["prof"] = profiler, prof
            if _state["cm"] is not None:
                try:
                    rf = torch.profiler.record_function(getattr(self, "phase", "phase"))
                    rf.__enter__()
                    self._trace_rf = rf
                except Exception:
                    pass
            return result

        def _exit(self, *exc):
            rf = getattr(self, "_trace_rf", None)
            if rf is not None:
                try:
                    rf.__exit__(None, None, None)
                except Exception:
                    pass
                try:
                    del self._trace_rf
                except Exception:
                    pass
            if (_state["cm"] is not None and _TRACE_WINDOW == "compute"
                    and getattr(self, "phase", None) == "cpu_step"
                    and getattr(self, "step", None) == 2
                    and _state.get("stopped") is None):
                torch.cuda.synchronize()
                _state["prof"].stop()
                _state["stopped"] = _state["prof"]
                _state["ready"] = True
                _export("compute_window_done")
            if (_state["cm"] is not None and _TRACE_WINDOW == "step"
                    and getattr(self, "phase", None) == "cpu_step"
                    and not _state["ready"]):
                _state["prof"].step()
                if _state["ready"]:
                    _export("schedule_done")
            return _orig_exit(self, *exc)

        Phase.__enter__, Phase.__exit__ = _enter, _exit
    else:
        # 对比口径：只包 DeepSpeedEngine.step（更新尾段），API 与示例一致。
        import deepspeed

        _orig_step = deepspeed.DeepSpeedEngine.step

        def _step(self, *args, **kwargs):
            if _state["cm"] is None and getattr(self, "global_steps", 0) == 0:
                torch.cuda.synchronize()
                _start()
            result = _orig_step(self, *args, **kwargs)
            if _state["cm"] is not None:
                _state["prof"].step()
            return result

        deepspeed.DeepSpeedEngine.step = _step
"""


def build_plan(stage, warmup, measured, nodes=2):
    engine = repro.REFERENCE["openwam"][str(stage)]["engine"]
    spec = RunSpec("openwam", "train", nodes, 8, 4, 1234, warmup, measured, engine=engine)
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
    parser.add_argument("--warmup", type=int, default=4,
                        help="预热步数；默认 4，使 profiler 周期收尾落在预热窗口，不污染计时步")
    parser.add_argument("--measured", type=int, default=4)
    parser.add_argument("--window", choices=("step", "compute"), default="step",
                        help="step=整个迭代；compute=前向+反向+更新（不含取数，开销最小）")
    parser.add_argument("--with-stack", action=argparse.BooleanOptionalAction, default=True,
                        help="记录 Python 调用栈；默认开（与已合并脚本一致），关掉可把 trace 从 GB 级降到百 MB 级")
    parser.add_argument("--record-shapes", action=argparse.BooleanOptionalAction, default=True,
                        help="记录算子输入形状；默认开，关掉可显著减小 trace 与导出耗时")
    parser.add_argument("--with-modules", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--with-flops", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--profile-memory", action=argparse.BooleanOptionalAction, default=False,
                        help="采集显存分配/释放事件；默认关（trace 更小，耗时数据不受影响）")
    parser.add_argument("--scope", choices=("step", "update"), default="step",
                        help="step=整个迭代（默认，含取数）；update=只包 DeepSpeedEngine.step")
    parser.add_argument("--gpu-ids", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True, help="本次运行的输出目录，必须不存在")
    args = parser.parse_args(argv)

    spec, plan = build_plan(args.stage, args.warmup, args.measured, args.nodes)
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
        TRACE_SCOPE=args.scope, TRACE_PROFILE_MEMORY=str(int(args.profile_memory)),
        TRACE_WITH_MODULES=str(int(args.with_modules)), TRACE_WITH_FLOPS=str(int(args.with_flops)),
        TRACE_WITH_STACK=str(int(args.with_stack)), TRACE_RECORD_SHAPES=str(int(args.record_shapes)),
        TRACE_WINDOW=args.window,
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

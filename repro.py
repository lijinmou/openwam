"""Launch and verify matched two-node training on S5000."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "runtime/source"
TOOLS = ROOT / "tools"
MODELS = {"motus": "5.0.0rc0", "openwam": "5.19.0"}
REFERENCE = json.loads((ROOT / "reference.json").read_text())
HCA = ",".join(f"mlx5_gdr_{i}" for i in range(8))
CHANNEL = re.compile(r"Channel[^\n]*?\b(\d+)\[[^\]]+\]\s*->\s*(\d+)\[[^\]]+\].*?\bvia\s+(\S+)")
sys.path.insert(0, str(SOURCE))

from model_benchmarks_20261012.adapters.contract import RunSpec, canonical_sha
from model_benchmarks_20261012.adapters.replay import make_plan, validate_plan


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2) + "\n")


def window():
    """Warmup/measured steps; the archived replay only covers the default 2/4."""
    warmup = int(os.environ.get("ZERO_REPRO_WARMUP", "2"))
    measured = int(os.environ.get("ZERO_REPRO_MEASURED", "4"))
    if min(warmup, measured) < 0 or measured < 1:
        raise ValueError("ZERO_REPRO_WARMUP must be >= 0 and ZERO_REPRO_MEASURED >= 1")
    return warmup, measured


def plan_for(model, stage):
    case = ROOT / "cases" / model
    engine = REFERENCE[model][str(stage)]["engine"]
    _nodes = int(os.environ.get("ZERO_REPRO_NODES", "2"))
    warmup, measured = window()
    spec = RunSpec(model, "train", _nodes, 8, 4, 1234, warmup, measured, engine=engine)
    pool = json.loads((case / "replay_pool.json").read_text().replace("@ROOT@", str(ROOT)))
    plan = make_plan(spec, pool)
    validate_plan(plan, spec)
    ids = {rank: [[item["sample_id"] for item in step["samples"]] for step in steps]
           for rank, steps in plan["ranks"].items()}
    if _nodes == 2 and (warmup, measured) == (2, 4):
        if canonical_sha(ids) != (case / "sample_ids_sha256.txt").read_text().strip():
            raise ValueError(f"Replay for {model} differs from archived sample order")
    elif _nodes == 2 and os.environ.get("ZERO_REPRO_ALLOW_NEW_WINDOW") != "1":
        raise ValueError("Non-default warmup/measured changes the replay; set ZERO_REPRO_ALLOW_NEW_WINDOW=1")
    return spec, plan, ids


def gpu_identity(source):
    if source:
        ids = read_json(source)
    else:
        rows = subprocess.check_output(["mthreads-gmi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
        ids = {row[0].strip(): row[1].strip() for row in csv.reader(rows.splitlines()) if len(row) == 2}
    slots = {str(i) for i in range(8)}
    if set(ids) != slots or len(set(ids.values())) != 8 or any(not isinstance(v, str) or not v.strip() for v in ids.values()):
        raise ValueError("Provide eight real GPU UUIDs mapped to local device indices 0–7")
    return ids


def check_runtime(model, gpu_ids):
    import torch_musa
    import torchada
    import torch
    import deepspeed

    expected = {"torch": "2.7.1.post1", "deepspeed": "0.19.3+3791c4da", "accelerate": "1.12.0",
                "torchada": "0.1.90", "transformers": MODELS[model], "torch_musa": "2.7.1.post1+b6d53a2"}
    import os, json
    stack = {}
    for name, pin in expected.items():
        actual = metadata.version("torch-musa") if name == "torch_musa" else metadata.version(name)
        stack[name] = {"actual": actual, "expected": pin, "match": actual == pin}
        if actual != pin and os.environ.get("OPENWAM_ALLOW_STACK_MISMATCH") != "1":
            raise ValueError(f"{name} is {actual}, expected {pin} in the active {model} environment")
    _outdir = Path(os.environ.get("MATCHED_OUTPUT") or str(ROOT))
    _outdir.mkdir(parents=True, exist_ok=True)
    (_outdir / "stack_versions.json").write_text(json.dumps(stack, indent=1))
    print("stack:", json.dumps({k: v["actual"] for k, v in stack.items()}))
    if not torch.musa.is_available():
        raise ValueError("MUSA backend not available in the container")
    if deepspeed.accelerator.get_accelerator().device_name() != "musa" or torch.musa.device_count() != 8:
        raise ValueError("Expected vendor DeepSpeed and eight visible MUSA GPUs")
    for i in range(8):
        name = re.sub(r"[^a-z0-9]", "", torch.musa.get_device_properties(i).name.lower())
        if "s5000" not in name:
            raise ValueError(f"Local device {i} is {name}, expected S5000")
    return gpu_identity(gpu_ids)


def check_inputs(model, plan):
    from model_benchmarks_20261012.adapters.native_factory import activate_repo
    from model_benchmarks_20261012.adapters.native_random import reference

    activate_repo(model, SOURCE)
    init = ROOT / "runtime/models" / model / "initialization"
    reference(init, model, 1234)
    if model == "openwam":
        if not (init / "native/config.yaml").is_file():
            raise FileNotFoundError("Run prepare.py data openwam first")
        for steps in plan["ranks"].values():
            for step in steps:
                for sample in step["samples"]:
                    if not Path(sample["episode"]).is_file():
                        raise FileNotFoundError(sample["episode"])
    else:
        data = ROOT / "datasets/motus/converted"
        if len(list(data.glob("clean/*/umt5_wan/*.pt"))) != 15:
            raise ValueError("Run prepare.py data motus to generate all 15 text caches")


def run(args):
    spec, plan, _ = plan_for(args.model, args.stage)
    if args.dry_run:
        print(json.dumps({"model": args.model, "stage": args.stage, "engine": spec.engine,
                          "nodes": 2, "gpus_per_node": 8, "batch_per_gpu": 8,
                          "replay_digest": canonical_sha(plan)}, indent=2))
        return 0
    check_inputs(args.model, plan)
    ids = check_runtime(args.model, args.gpu_ids)
    subprocess.run(["ip", "-brief", "address", "show", args.interface], check=True)
    subprocess.run(["ibv_devinfo", "-l"], check=True)

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    identities = out / "local_gpu_ids.json"
    replay = out / "batch_replay.json"
    config = out / "data_config.yaml"
    write_json(identities, ids)
    write_json(replay, plan)
    template = (ROOT / "cases" / args.model / "data_config.yaml").read_text()
    config.write_text(template.replace("@ROOT@", str(ROOT)))
    write_json(out / "run_request.json", {"model": args.model, "stage": args.stage, "rank": args.rank,
               "batch": 8, "engine": spec.engine, "profile": args.profile,
               "data_config_sha256": sha256(config.read_bytes()).hexdigest()})

    env = {k: v for k, v in os.environ.items() if not k.startswith(("NCCL_", "MCCL_", "NEW_MODEL_"))}
    # Opt-in communication experiments: names listed in OPENWAM_MCCL_EXTRA are
    # forwarded from the launcher (the fixed settings below still win on clash).
    for _name in filter(None, (x.strip() for x in os.environ.get("OPENWAM_MCCL_EXTRA", "").split(","))):
        if _name.startswith("MCCL_") and _name in os.environ:
            env[_name] = os.environ[_name]
    env.update(
        PYTHONPATH=os.pathsep.join((str(TOOLS), str(SOURCE))), PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false", WANDB_DISABLED="true", WANDB_MODE="disabled",
        CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7", MUSA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7", NNODES=str(args.nodes),
        MATCHED_BACKEND="musa", MATCHED_ROOT=str(ROOT), MATCHED_OUTPUT=str(out),
        MATCHED_STEPS=str(sum(window())),
        NEW_MODEL_SHORT_VALIDATION="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        ZERO_REPRO_GPU_IDENTITIES=str(identities), ZERO_REPRO_PROFILE="1" if args.profile else "0",
        MCCL_SOCKET_IFNAME=args.interface, GLOO_SOCKET_IFNAME=args.interface, MCCL_IB_DISABLE="0",
        MCCL_IB_HCA=args.hca, MCCL_IB_GID_INDEX=str(args.gid_index), MCCL_NET_SHARED_BUFFERS="0",
        MCCL_CROSS_NIC="1", MCCL_DEBUG="INFO", MCCL_DEBUG_FILE=str(out / "comm.%h.%p.log"),
    )
    command = [sys.executable, "-m", "torch.distributed.run", f"--nnodes={args.nodes}", "--nproc-per-node=8",
               f"--node-rank={args.rank}", f"--master-addr={args.master}", f"--master-port={args.port}",
               "--log-dir", str(out / "torchrun_logs"), "--redirects", "3", "--tee", "3",
               str(TOOLS / "backend_entry.py"), "--module", "model_benchmarks_20261012.adapters.runner", "--",
               "--model", args.model, "--mode", "train", "--config", str(config), "--checkpoint",
               str(ROOT / "runtime/models" / args.model / "initialization"), "--random-init", "--replay-plan",
               str(replay), "--output-dir", str(out), "--batch-size", "8", "--workers", "4", "--nodes", str(args.nodes),
               "--node-rank", str(args.rank), "--warmup", str(window()[0]),
               "--measured", str(window()[1]), "--seed", "1234",
               "--engine", spec.engine, "--mfu-samples", "0", "--timing-only"]
    print(f"{args.model} ZeRO-{args.stage} rank {args.rank} logs to {out / 'launcher.log'}", flush=True)
    with (out / "launcher.log").open("w") as log:
        rc = subprocess.run(command, cwd=SOURCE, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    write_json(out / "exit.json", {"returncode": rc})
    return rc


def require(condition, context):
    if not condition:
        raise ValueError(context)


def verify_stage(model, stage, dirs):
    spec, _, expected_ids = plan_for(model, stage)
    expected_config = REFERENCE[model][str(stage)]["effective_engine_config"]
    timings, devices, samples = [], set(), {}
    transports = Counter()
    for node, directory in enumerate(dirs):
        req = read_json(directory / "run_request.json")
        require((req["model"], req["stage"], req["rank"], req["batch"], req["engine"], req["profile"])
                == (model, stage, node, 8, spec.engine, False), f"Mismatched or profiled run: {directory}")
        require(read_json(directory / "exit.json")["returncode"] == 0, f"Launcher failed: {directory}")
        logs = list(directory.glob("comm.*.log"))
        require(len(logs) == 8, f"Missing rank MCCL logs: {directory}")
        for log in logs:
            for src, dst, transport in CHANNEL.findall(log.read_text(errors="replace")):
                if int(src) // 8 != int(dst) // 8:
                    transports[transport] += 1
        for rank in range(node * 8, node * 8 + 8):
            def record(name):
                return read_json(directory / f"{name}_r{rank}.json")

            steps = record("cuda_steps")["gpu_update_intervals_ms"]
            loss = record("losses")
            require(len(steps) == 4 and all(math.isfinite(x) and x > 0 for x in steps), f"Timing rank {rank}")
            require(len(loss) == 6 and all(math.isfinite(x) for x in loss), f"Loss rank {rank}")
            timings.append(steps)
            device = record("device")
            require(device["rank"] == rank and "s5000" in device["gpu_name"].lower(), f"Device rank {rank}")
            devices.add(device["gpu_uuid"])
            group = record("actual_shard_group")
            require(group["ranks"] == list(range(16)) and group["zero_stage"] == stage, f"Group rank {rank}")
            engine = record("engine_audit")
            require(engine.get("completed_optimizer_updates", engine.get("global_steps")) == 6
                    and engine["offload"] == "none" and engine["master_dtype"] == "FP32"
                    and engine["master_device"] == "musa"
                    and engine["parameters_partitioned"] == (stage == 3), f"Native engine rank {rank}")
            require(engine["resolved_native_deepspeed_config"] == expected_config, f"Effective config rank {rank}")
            backend = record("backend_evidence")
            require(backend["backend"] == "musa" and backend["gradient_sample_finite"] is not False,
                    f"Backend/gradient rank {rank}")
            rows = record("samples")["steps"]
            require([row["sample_ids"] for row in rows] == expected_ids[str(rank)], f"Sample order rank {rank}")
            samples[rank] = [row["source_evidence"] for row in rows]
    require(len(devices) == 16, "Expected 16 physical GPUs")
    require(transports and all(x.startswith("NET/IB/") and "/GDRDMA" in x for x in transports),
            f"Cross-node GDRDMA not verified: {dict(transports)}")
    slowest = list(map(max, zip(*timings)))
    return {"gpu_seconds_per_sample": median(slowest) / 8000, "slowest_rank_step_ms": slowest,
            "cross_node_transport_counts": dict(transports)}, samples


def compare(args):
    z2, samples2 = verify_stage(args.model, 2, args.zero2)
    z3, samples3 = verify_stage(args.model, 3, args.zero3)
    require(samples2 == samples3, "The two stages selected different episodes/frames; use identical data paths")
    first, second = z2["gpu_seconds_per_sample"], z3["gpu_seconds_per_sample"]
    print(json.dumps({"model": args.model, "zero2": z2, "zero3": z3,
                      "zero3_to_zero2_gpu_seconds_per_sample_ratio": second / first,
                      "zero2_time_reduction_percent": (1 - first / second) * 100}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest="operation", required=True)
    launch = operations.add_parser("run")
    launch.add_argument("model", choices=MODELS)
    launch.add_argument("--stage", type=int, choices=(2, 3), required=True)
    launch.add_argument("--rank", type=int, choices=(0, 1), default=0)
    launch.add_argument("--master")
    launch.add_argument("--port", type=int, default=29620)
    launch.add_argument("--interface", default="bond0")
    launch.add_argument("--hca", default=HCA)
    launch.add_argument("--gid-index", type=int, default=3)
    launch.add_argument("--gpu-ids", type=Path)
    launch.add_argument("--output", type=Path)
    launch.add_argument("--nodes", type=int, default=2)
    launch.add_argument("--profile", action="store_true")
    launch.add_argument("--dry-run", action="store_true")
    verify = operations.add_parser("compare")
    verify.add_argument("model", choices=MODELS)
    verify.add_argument("--zero2", type=Path, nargs=2, required=True, metavar=("NODE0", "NODE1"))
    verify.add_argument("--zero3", type=Path, nargs=2, required=True, metavar=("NODE0", "NODE1"))
    args = parser.parse_args()
    if args.operation == "compare":
        compare(args)
        return 0
    if not args.dry_run and not (args.master and args.output):
        launch.error("--master and --output are required for training")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())

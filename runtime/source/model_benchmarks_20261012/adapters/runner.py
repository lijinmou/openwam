"""One native-model workload over the unchanged legacy event/output schema.

Entry is used by capacity probes and Nsight wrappers. No cloud submission,
checkpoint generation, network model fetch or periodic timing-window writes.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import time
from .contract import (RunSpec, canonical_sha, file_sha, LABELS, MODEL_REVISIONS,
                       NATIVE_ZERO_ENGINES, PROFILE_ZERO_ENGINES, VPP2_ZERO3_ENGINE, UNSUPPORTED_MODEL_ZERO3_ENGINE,
                       UNSUPPORTED_MODEL_ZERO1_ENGINE, UNSUPPORTED_MODEL_ZERO2_ENGINE, UNSUPPORTED_MODEL_ZERO_ENGINES,
                       MOTUS_ZERO_ENGINES, OPENWAM_ZERO_ENGINES, VPP2_ZERO1_ENGINE, VPP2_ZERO2_ENGINE)
from .checkpoint import verify_bundle, verify_bundle_cohort, cpu_batch_digest
from .datasets import build_dataset
from .engine import engine_config, state0_audit, verify_capacity_authorization, require_zero3_readiness
from .instrumentation import Phase, move_to_device, make_loader
from .legacy import ROOT, profile_io
from .native_calls import train_call, prepare_training_batch
from .native_factory import activate_repo, make_model, move_native, build_optimizer, infer_native
from .replay import validate_plan


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    temporary.replace(path)


class _DiagPhase:
    """Opt-in (ZERO_REPRO_STEP_DIAG=1) per-phase CPU/MUSA timing.

    The default path returns the untouched Phase object, so normal and profiled
    runs keep exactly the same behaviour and overhead.
    """

    def __init__(self, inner, sink, step, name):
        self.inner, self.sink, self.step, self.name = inner, sink, step, name

    def __enter__(self):
        import torch
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        self.start_event, self.start_ns = start, time.monotonic_ns()
        return self.inner.__enter__()

    def __exit__(self, *exc):
        import torch
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        self.sink.append({"step": self.step, "phase": self.name,
                          "cpu_ms": (time.monotonic_ns() - self.start_ns) / 1e6,
                          "start_event": self.start_event, "end_event": end})
        return self.inner.__exit__(*exc)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODEL_REVISIONS), required=True)
    parser.add_argument("--mode", choices=("train", "inference"), required=True)
    parser.add_argument("--config", type=Path, required=True, help="Resolved native data/run YAML")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument('--random-init', action='store_true',
                        help='Explicit supported native seeded construction; no weight load/save')
    parser.add_argument("--replay-plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--nodes", type=int, choices=(1, 2, 4, 6, 7, 8, 10), required=True)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--measured", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--engine", choices=("torch_ddp_fp32_master", "deepspeed_stage0_full_replica", "deepspeed_zero3_no_offload", "native_inference", "unsupported_model_native_adamw_ema", *sorted(PROFILE_ZERO_ENGINES)), required=True)
    parser.add_argument("--capacity-only", action="store_true")
    parser.add_argument("--capacity-evidence", type=Path)
    parser.add_argument("--optimizer-approval", type=Path, help="Explicit approval of audited DDP FP32 master AdamW semantics")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--timing-only", action="store_true",
                        help="No capture; time normal training, then sample FLOPs separately")
    parser.add_argument("--mfu-samples", type=int, default=3)
    parser.add_argument("--sampled-mfu", action="store_true",
                        help="Full measured-window trace, no warmup trace, sampled post-window MFU")
    parser.add_argument('--collector', choices=('nsys', 'minimal'), default='nsys')
    return parser.parse_args()


def metadata(spec, args, counts, manifest_sha, plan_sha, rank, local_rank, gpu, optimizer_options):
    return {**spec.metadata(), "model": LABELS[spec.model], "node_count": spec.nodes,
        "node_rank": args.node_rank, "host": socket.gethostname(), "visible_gpus": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "parameter_count": counts["parameters"], "trainable_parameter_count": counts["trainable"],
        "checkpoint": str(args.checkpoint), "checkpoint_manifest_sha256": manifest_sha,
        "replay_plan_sha256": plan_sha, "model_config_sha256": file_sha(args.config),
        "workload_sha256": canonical_sha(spec.metadata()), "parallel_mode": spec.engine,
        "optimizer": "AdamW" if spec.mode == "train" else "none", "optimizer_config": optimizer_options,
        "batch_size_per_rank": spec.batch_size, "num_workers_per_rank": spec.workers,
        "steps": spec.total, "warmup_steps": spec.warmup, "seq_len": 1,
        "profile": args.profile, "gpu_name": gpu,
        "data_work_scope": "native_video_decode_resize_state_action_prompt_no_latent_feature_cache",
        "data_pipeline_contract": "new_native_subset_same_worker_boundaries_v1",
        "input_mode": "training_dataset", "random_weights": True,
        "world_size": spec.world_size if spec.mode == "train" else 8,
        "sampling_world_size": spec.world_size, "warmup_requests": spec.warmup,
        "measure_requests": spec.measured, "total_requests": spec.total,
        "batch_size_per_replica": spec.batch_size,
        "config_sha256": file_sha(args.config), "seed": spec.seed,
        "request_mode": "closed_loop_independent_replicas_no_queue",
        "pytorch_rank": rank, "pytorch_local_rank": local_rank}


def execute(args):
    execution_start = time.monotonic()
    import torch
    import torch.distributed as dist
    from omegaconf import OmegaConf
    spec = RunSpec(args.model, args.mode, args.nodes, args.batch_size, args.workers,
                   args.seed, args.warmup, args.measured, engine=args.engine)
    light = getattr(args, 'timing_only', False)
    detailed = getattr(args, 'sampled_mfu', False)
    minimal = getattr(args, 'collector', 'nsys') == 'minimal'
    if minimal and not detailed:
        raise ValueError('Minimal collector requires detailed sampled-MFU mode')
    if minimal:
        os.environ['NEW_MODEL_COLLECTOR'] = 'minimal'
    sampled_mode = light or detailed
    step_diag_enabled = os.environ.get("ZERO_REPRO_STEP_DIAG") == "1"
    grad_norm_enabled = os.environ.get("ZERO_REPRO_GRAD_NORM") == "1"
    # Host-synchronizing checks inside the step drain the async queue and leave the
    # GPU idle (measured: 47 ms at the grad-norm read, 14 ms at the loss check).
    # Deferring them to the end of the run keeps identical evidence: non-finite
    # losses are still rejected by the existing end-of-run check.
    defer_sync = os.environ.get("OPENWAM_DEFER_SYNC") == "1"
    step_diag, grad_norms = [], []
    sampled_steps, sampled_cpu = [], {}
    if sampled_mode:
        from .flops_replay import sample_steps
        if (args.capacity_only or (spec.mode == 'train' and spec.engine not in PROFILE_ZERO_ENGINES)
                or (spec.mode == 'inference' and spec.engine != 'native_inference')
                or light and args.profile or detailed and not args.profile or light and detailed):
            raise ValueError('Sampled MFU requires native training/inference; capture only in detailed mode')
        sampled_steps = ([] if light and args.mfu_samples == 0 else
                         sample_steps(spec.warmup, spec.measured, args.mfu_samples))
    if not 0 <= args.node_rank < args.nodes:
        raise ValueError("Invalid node rank")
    if args.capacity_only and (args.warmup != 1 or args.measured not in (1, 5) or args.profile):
        raise ValueError("Capacity is two or six real steps without trace; not a formal result")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != (spec.world_size if spec.mode == "train" else 8):
        raise ValueError("Wrong torchrun world size")
    sampling_rank = rank if spec.mode == "train" else args.node_rank * 8 + local_rank
    recording_rank = rank if spec.mode == "train" else local_rank
    if local_rank not in range(8):
        raise ValueError("Exactly eight local GPUs required")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / f"main_r{recording_rank}.jsonl").exists():
        raise FileExistsError("Refusing to overwrite prior input/timing evidence")
    repo = activate_repo(spec.model, ROOT)
    if spec.engine == "torch_ddp_fp32_master":
        if args.optimizer_approval is None:
            raise ValueError("DDP FP32-master wrapper candidate needs explicit reviewed optimizer approval")
        approval = json.loads(args.optimizer_approval.read_text())
        if approval.get("model") != spec.model or approval.get("engine") != spec.engine or approval.get("approved") is not True:
            raise ValueError("Wrong optimizer semantics approval")
    plan = json.loads(args.replay_plan.read_text())
    plan_sha = validate_plan(plan, spec)
    # Seed before CPU construction; this construction is immediately overwritten
    # by the one shared saved random checkpoint, never independently benchmarked.
    torch.manual_seed(spec.seed)
    torch.cuda.set_device(local_rank)
    if minimal and spec.mode == 'train':
        import deepspeed.utils.nvtx
        deepspeed.utils.nvtx.enable_nvtx = False
    device = torch.device("musa", local_rank)
    torch.cuda.reset_peak_memory_stats()
    # Startup and failed-first-update evidence, never inside measured steps.
    from .gpu_smoke import device_memory_snapshot
    atomic_json(args.output_dir / f'memory_start_r{recording_rank}.json', device_memory_snapshot())
    # The inference cohort has a local eight-process CPU-only startup group.
    # It performs no collective in the request window and is not DDP inference.
    dist.init_process_group("mccl" if spec.mode == "train" else "gloo")
    from . import local_sharding
    if spec.mode == 'train':
        local_sharding.install()
    from profiler_metrics_20261012.runtime import MetricsRun
    metrics = MetricsRun(args.output_dir, recording_rank, local_rank, [device],
                         node_rank=args.node_rank, local_world_size=8,
                         enabled=args.profile and not detailed, torch_module=torch)
    args._failure_stage = "checkpoint_integrity"
    if getattr(args, 'random_init', False):
        from .native_random import reference
        manifest, manifest_sha = reference(args.checkpoint, spec.model, spec.seed)
    else:
        manifest, manifest_sha = verify_bundle_cohort(args.checkpoint, spec.model, dist)
    startup = None
    if spec.engine in {VPP2_ZERO3_ENGINE, MOTUS_ZERO_ENGINES[2], OPENWAM_ZERO_ENGINES[2], *UNSUPPORTED_MODEL_ZERO_ENGINES} or args.profile:
        from .startup_coordination import StartupCoordinator
        import faulthandler
        startup = StartupCoordinator(dist, args.output_dir, recording_rank, timeout_seconds=7200)
        # Only startup diagnostics; cancelled before training/profiling starts.
        faulthandler.dump_traceback_later(120, repeat=True)
    if spec.engine == "deepspeed_zero3_no_offload":
        if args.capacity_evidence is None:
            raise ValueError("Missing full-replica bs1 OOM authorization evidence")
        capacity_evidence = json.loads(args.capacity_evidence.read_text())
        verify_capacity_authorization(spec, capacity_evidence)
        if capacity_evidence["checkpoint_manifest_sha256"] != manifest_sha:
            raise ValueError("ZeRO3 capacity proof belongs to a different saved checkpoint")
        # GPU/native constructor proof is deliberately separate from a config
        # flag. No fake ready path which would first allocate the whole model.
        require_zero3_readiness(manifest, spec.model)
        raise RuntimeError("ZeRO3 native partition factory still requires model-specific GPU validation; full model .to(cuda) is forbidden")
    args._failure_stage = "native_cpu_constructor"
    if startup: startup.mark('native_cpu_constructor_and_checkpoint_load')
    constructor = make_model
    if getattr(args, 'random_init', False):
        from .native_random import make_model as constructor
        if spec.mode=='inference':
            from .native_random_inference import make_model as constructor
    model, native_cfg, counts = constructor(spec.model, args.checkpoint, manifest, spec.mode,
                                           batch_size=spec.batch_size)
    if startup: startup.mark('native_cpu_constructor_and_checkpoint_load_done')
    data_cfg = OmegaConf.load(args.config)
    dataset, collator = build_dataset(spec.model, data_cfg, mode=spec.mode)
    if startup: startup.mark('native_dataset_constructor_done')
    io = profile_io()
    loader = make_loader(dataset, collator, plan["ranks"][str(sampling_rank)], spec,
                         args.output_dir, recording_rank, args.profile, defer_capture=detailed)
    events, samples, losses, completions, warmup_hashes = [], [], [], [], []
    def phase(step, name):
        inner = Phase(events, recording_rank, step, name, args.profile and not minimal,
                      record=(not sampled_mode or step >= spec.warmup)
                             and (not light or name == 'cpu_step'))
        return _DiagPhase(inner, step_diag, step, name) if step_diag_enabled else inner
    io.register_events(args.output_dir, recording_rank, events)
    iterator = io.profile_iterator(loader)
    optimizer_options = {}
    if spec.mode == "train":
        class NativeForward(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.native = model
            def forward(self, batch):
                return train_call(spec.model, self.native, batch, config=native_cfg)
        wrapped = NativeForward()
        native_zero = spec.engine in PROFILE_ZERO_ENGINES
        if native_zero:
            args._failure_stage = "native_zero_prepare"
            if spec.engine in MOTUS_ZERO_ENGINES:
                from .motus_zero import MotusZeroProfile
                engine = MotusZeroProfile(spec, repo, model, wrapped, native_cfg, counts, device, startup=startup)
            elif spec.engine in OPENWAM_ZERO_ENGINES:
                from .openwam_zero import OpenWAMZeroProfile
                engine = OpenWAMZeroProfile(spec, repo, model, wrapped, native_cfg, counts, device, startup=startup)
            elif spec.engine in (VPP2_ZERO1_ENGINE, VPP2_ZERO2_ENGINE):
                from .vpp2_zero12 import VPP2Zero12Profile
                engine = VPP2Zero12Profile(spec, repo, model, wrapped, native_cfg, counts, device, startup=startup)
            elif spec.engine == VPP2_ZERO3_ENGINE:
                from .vpp2_zero3 import VPP2Zero3Profile
                engine = VPP2Zero3Profile(spec, repo, model, native_cfg, counts, device, startup=startup)
            elif spec.engine == UNSUPPORTED_MODEL_ZERO3_ENGINE:
                from .unsupported_model_zero3 import UNSUPPORTED_MODELZero3Profile
                engine = UNSUPPORTED_MODELZero3Profile(spec, repo, model, wrapped, native_cfg, counts, device, startup=startup)
            elif spec.engine in (UNSUPPORTED_MODEL_ZERO1_ENGINE, UNSUPPORTED_MODEL_ZERO2_ENGINE):
                from .unsupported_model_zero12 import UNSUPPORTED_MODELZero12Profile
                engine = UNSUPPORTED_MODELZero12Profile(spec, repo, model, wrapped, native_cfg, counts, device, startup=startup)
            else:
                from .native_zero_profile import NativeZeroProfile
                engine = NativeZeroProfile(spec, repo, model, wrapped, native_cfg, counts, device)
            optimizer_options = engine.optimizer_options
            audit = engine.audit(require_states=False)
            if spec.engine in OPENWAM_ZERO_ENGINES or spec.engine in MOTUS_ZERO_ENGINES:
                from .shard_group_evidence import capture_shard_group
                atomic_json(args.output_dir / f"actual_shard_group_r{recording_rank}.json",
                            capture_shard_group(engine))
            scheduler = None  # Native engine owns the original external scheduler.
        else:
            args._failure_stage = "full_replica_gpu_state"
            move_native(spec.model, model, device)
            optimizer, optimizer_options = build_optimizer(spec.model, model, native_cfg)
            clip = (float(native_cfg.train_cfg.max_grad_norm) if spec.model == 'unsupported_model' else
                    float(native_cfg.training.get("grad_clip_norm", native_cfg.training.get("max_grad_norm", 1))) if "training" in native_cfg else float(native_cfg.get('max_grad_norm',1)))
            if spec.engine == 'unsupported_model_native_adamw_ema':
                from .unsupported_model_native import NativeUNSUPPORTED_MODELEngine
                engine=NativeUNSUPPORTED_MODELEngine(model,optimizer,native_cfg,local_rank)
                audit=engine.audit()
            elif spec.engine == "torch_ddp_fp32_master":
                from .fp32_master import DDPTrainEngine
                engine = DDPTrainEngine(wrapped, optimizer, clip, local_rank)
                audit = engine.audit()
            else:
                import deepspeed
                ds_config = engine_config(spec, max_grad_norm=clip)
                engine, _, _, _ = deepspeed.initialize(model=wrapped, optimizer=optimizer, config=ds_config,
                                                     model_parameters=[p for p in wrapped.parameters() if p.requires_grad])
                audit = state0_audit(engine, counts["trainable"])
            # In particular catch a native explicit-FP32 exception lost by a blanket
            # BF16 engine conversion. This never silently changes the precision.
            from .checkpoint import validate_tensor_manifest
            expected = manifest["tensor_manifest"]
            if set(expected) == {"train", "inference"}: expected = expected["train"]
            validate_tensor_manifest(model, expected)
            from .schedulers import build_scheduler
            if spec.model == 'unsupported_model':
                scheduler=None # Exact native strategy performs scheduler + EMA in step().
            else:
                scheduler_optimizer = (engine.master.optimizer if spec.engine == "torch_ddp_fp32_master"
                                       else engine.optimizer.optimizer)
                scheduler = build_scheduler(spec.model, scheduler_optimizer, native_cfg, spec.world_size)
            # VPP2 explicitly keeps frozen encoders in eval while only DiT/proprio
            # train. OpenWAM likewise sets frozen-module modes at construction.
            native_modes = [(module, module.training) for module in model.modules()]
            engine.train()
            if spec.model != "motus":
                for module, training in native_modes:
                    module.training = training
    else:
        args._failure_stage = "native_inference_gpu_state"
        move_native(spec.model, model, device)
        model.eval()
        prepare, predict, postprocess, audit = infer_native(spec.model, model, native_cfg, args.checkpoint, manifest,
            random_init=getattr(args,'random_init',False))
        counts["parameters"] += audit.get("external_text_encoder_frozen_parameters", 0)
    from backend_identity import build_device_record
    device_record = build_device_record(recording_rank, sampling_rank, local_rank)
    gpu = device_record['gpu_name']
    atomic_json(args.output_dir / f"device_r{recording_rank}.json", device_record)
    torch.cuda.synchronize()
    atomic_json(args.output_dir / f'memory_initialized_r{recording_rank}.json', device_memory_snapshot())
    startup_memory = {"allocated_bytes": torch.cuda.max_memory_allocated(),
                      "reserved_bytes": torch.cuda.max_memory_reserved()}
    torch.cuda.reset_peak_memory_stats()
    if startup:
        startup.mark('model_initialization_complete')
        faulthandler.cancel_dump_traceback_later()
    from .perf_opt import install_perf_options
    install_perf_options(model)
    active = {name: os.environ.get(name, "0") for name in
              ("OPENWAM_TEXT_EMBED_CACHE", "OPENWAM_FAST_VIDEO_PREPROCESS",
               "OPENWAM_ZERO3_PACK_PERSIST_ALLGATHER")}
    if any(value == "1" for value in active.values()):
        print(f"PERF_OPTIONS rank={recording_rank} {active}", flush=True)
    dist.barrier()  # Startup only; never insert per-step synchronization.
    if args.profile and not detailed:
        torch.cuda.profiler.start()
    collector = None
    if minimal:
        from .minimal_capture import MinimalCapture
        collector = MinimalCapture(args.output_dir, recording_rank)
    warmup_start = time.monotonic()
    for step in range(spec.total):
        if sampled_mode and step == spec.warmup:
            torch.cuda.synchronize()
            if detailed:
                metrics = MetricsRun(args.output_dir, recording_rank, local_rank, [device],
                    node_rank=args.node_rank, local_world_size=8, enabled=True, torch_module=torch)
                if not metrics.enabled:
                    raise ValueError('Detailed measured-window metrics must be enabled')
                if len(metrics.registration['scopes']) != 1 or metrics.registration['errors']:
                    raise ValueError('Detailed metrics GPU registration failed: '+str(metrics.registration['errors']))
            dist.barrier()  # One window boundary, never a per-step barrier.
            if detailed:
                if minimal:
                    collector.start()
                else:
                    torch.cuda.profiler.start()
                loader.dataset.buffer.capture_gate.value = True
            measured_start = time.monotonic()
            boundary = torch.cuda.Event(enable_timing=True)
            boundary.record()
            completions.append(boundary)
            print(f'TIMING_STAGE rank={recording_rank} warmup_done seconds={measured_start-warmup_start:.3f}', flush=True)
        args._failure_stage = f"{spec.mode}_step_{step}"
        record = plan["ranks"][str(sampling_rank)][step]
        torch.manual_seed(record["noise_seed"])
        with phase(step, "cpu_step"):
            if spec.mode == "train":
                with phase(step, "cpu_batch_next") as input_phase:
                    packet = next(iterator)
                    if len(packet.sample_ids) != spec.batch_size:
                        raise ValueError('Native collator changed the requested training batch')
                    input_phase.detail.update(sample_ids=packet.sample_ids, epoch=record["epoch"])
                    if step in sampled_steps:
                        sampled_cpu[step] = packet.data  # Hash after the timed window, not inside it.
                    if not light and step < min(4, spec.warmup):
                        warmup_hashes.append(cpu_batch_digest(packet.data))
                with phase(step, "cpu_h2d"):
                    batch = prepare_training_batch(spec.model, model, packet.data, device)
                with phase(step, "cpu_forward"):
                    if native_zero:
                        loss = engine.forward(batch)
                    else:
                        engine.zero_grad()
                        loss = engine(batch)
                    # Native trainers check finite loss; preserve the check.
                    if not defer_sync and not bool(torch.isfinite(loss).all()):
                        raise FloatingPointError(f"Non-finite loss in step {step}")
                if native_zero:
                    engine.backward_step(loss, lambda name: phase(step, name))
                else:
                    with phase(step, "cpu_backward"):
                        engine.backward(loss)
                    with phase(step, "cpu_optimizer"):
                        before = engine.global_steps
                        engine.step()
                        if scheduler is not None:
                            scheduler.step()
                        if engine.global_steps != before + 1:
                            raise RuntimeError("An optimizer update, not a microbatch, must be one step")
                if grad_norm_enabled:
                    # native_zero wraps the DeepSpeed engine, so read the inner one.
                    inner = getattr(engine, "engine", engine)
                    try:
                        value = inner.get_global_grad_norm()
                    except Exception:
                        value = None
                    if value is None:
                        optimizer = getattr(inner, "optimizer", None)
                        value = getattr(optimizer, "_global_grad_norm", None) if optimizer is not None else None
                    if defer_sync and isinstance(value, torch.Tensor):
                        grad_norms.append(value.detach().clone())
                    else:
                        grad_norms.append(None if value is None else float(value))
                if not sampled_mode or step >= spec.warmup:
                    completion = torch.cuda.Event(enable_timing=True)
                    completion.record()
                    completions.append(completion)
                losses.append(loss.detach())
            else:
                with phase(step, "cpu_input"):
                    with phase(step, "cpu_batch_next"):
                        packet = next(iterator)
                        if step in sampled_steps:
                            sampled_cpu[step] = packet.data
                        if step < min(4, spec.warmup):
                            warmup_hashes.append(cpu_batch_digest(packet.data))
                    item = prepare(packet.data, record["noise_seed"])
                    item = move_to_device(item, device)
                with torch.inference_mode(), phase(step, "cpu_forward"):
                    result = predict(item, record["noise_seed"])
                    torch.cuda.synchronize(device)
                with phase(step, "cpu_output"):
                    result = postprocess(result)
                if sampled_mode and step >= spec.warmup:
                    completion = torch.cuda.Event(enable_timing=True)
                    completion.record()
                    completions.append(completion)
                losses.append(result)
            samples.append({"rank": recording_rank, "sampling_rank": sampling_rank, "step": step,
                            "epoch": record["epoch"], "sample_ids": packet.sample_ids,
                            "source_evidence": packet.source_evidence,
                            "augmentation_seed": record["augmentation_seed"], "noise_seed": record["noise_seed"]})
            if spec.mode == "inference":
                if not hasattr(result, "shape"):
                    raise ValueError("Native action output must have an auditable real shape")
                samples[-1]["action_shape"] = list(result.shape)
            args._completed_updates_or_requests = step + 1
        if step % 10 == 0:
            print(f'MEASURE rank={recording_rank} {step+1}/{spec.total}', flush=True)
    torch.cuda.synchronize()
    measured_end = time.monotonic()
    if step_diag_enabled:
        resolved = []
        for item in step_diag:
            row = {k: v for k, v in item.items() if not k.endswith("_event")}
            row["gpu_ms"] = item["start_event"].elapsed_time(item["end_event"])
            resolved.append(row)
        atomic_json(args.output_dir / f"step_diag_r{recording_rank}.json",
                    {"rank": recording_rank, "phases": resolved})
    runtime_memory = {"allocated_bytes": torch.cuda.max_memory_allocated(),
                      "reserved_bytes": torch.cuda.max_memory_reserved()}
    # Drain every local rank before stopping Nsight; first rank stopping must
    # not truncate a slower rank's final request. Outside all cpu_step ranges.
    dist.barrier()
    capture_stop_start = time.monotonic()
    if args.profile:
        if minimal:
            collector.stop()
            startup.ready('minimal_collector_stopped')
        else:
            from .startup_coordination import stop_capture
            stop_capture(torch.cuda.profiler, startup)
    capture_stop_seconds = time.monotonic()-capture_stop_start
    if detailed:
        loader.dataset.buffer.capture_gate.value = False
        metrics.finish(success=True)  # Stop NVML before the three extra MFU updates.
    if spec.mode == "train":
        audit = (engine.finish_timed_window() if native_zero else
                 engine.audit(require_states=True) if spec.engine in {"torch_ddp_fp32_master",'unsupported_model_native_adamw_ema'}
                 else state0_audit(engine, counts["trainable"], require_states=True))
        loss_values = [float(loss) for loss in losses]
        if not all(__import__("math").isfinite(x) for x in loss_values):
            raise FloatingPointError("Non-finite completed training losses")
        atomic_json(args.output_dir / f"losses_r{recording_rank}.json", loss_values)
        if grad_norm_enabled:
            atomic_json(args.output_dir / f"grad_norms_r{recording_rank}.json",
                        [None if value is None else float(value) for value in grad_norms])
        atomic_json(args.output_dir / f"cuda_steps_r{recording_rank}.json", {"rank": recording_rank,
            "gpu_update_intervals_ms": [a.elapsed_time(b) for a, b in zip(completions, completions[1:])]})
        atomic_json(args.output_dir / f"samples_r{recording_rank}.json", {"rank": recording_rank,
                                                                  "steps": samples, "warmup_batch_hashes": warmup_hashes})
    else:
        import numpy as np
        for sample, action in zip(samples, losses):
            sample['action_finite'] = bool(np.isfinite(action).all())
            if not sample['action_finite']:
                raise FloatingPointError('Nonfinite native action output')
            io.write_jsonl(args.output_dir / f"requests_r{recording_rank}.jsonl", sample)
        atomic_json(args.output_dir / f"inputs_r{recording_rank}.json", {
            "rank": recording_rank, "steps": samples, "warmup_batch_hashes": warmup_hashes})
    if spec.mode == 'train' and local_sharding.enabled():
        topology = local_sharding.verify_replicas(engine.engine)
        audit['node_local_sharding'] = topology
        atomic_json(args.output_dir / f'local_shard_r{recording_rank}.json', topology)
    atomic_json(args.output_dir / f"engine_audit_r{recording_rank}.json", audit)
    atomic_json(args.output_dir / f"capacity_r{recording_rank}.json", {
        "status": "PASS", "capacity_only": args.capacity_only, "batch_size": spec.batch_size,
        "engine": spec.engine, "model": spec.model, **device_record,
        "checkpoint_manifest_sha256": manifest_sha, "real_completed_updates_or_requests": spec.total,
        "peak_allocated_bytes": max(startup_memory['allocated_bytes'], runtime_memory['allocated_bytes']),
        "peak_reserved_bytes": max(startup_memory['reserved_bytes'], runtime_memory['reserved_bytes']),
        "initialization_peak": startup_memory, "runtime_peak": runtime_memory,
        "FLOPs_replay_excluded": True})
    if local_rank == 0:
        meta = metadata(spec, args, counts, manifest_sha, plan_sha, rank, local_rank, gpu, optimizer_options)
        if getattr(args, 'random_init', False):
            from .native_random import constructor_seed
            meta.update(checkpoint=None, checkpoint_saved=False,
                        initialization='native_random_each_run', initialization_identity=manifest_sha,
                        native_constructor_seed=constructor_seed(spec.model,spec.seed),
                        checkpoint_identity_kind='legacy_identity_field_is_random_descriptor_not_saved_weights')
        meta.update(local_sharding.metadata())
        meta.update(pytorch=torch.__version__, cuda=torch.version.cuda,
                    peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved())
        if sampled_mode:
            from .operator_flops import model_spec
            meta.update(timing_only=light, mfu_sample_steps=sampled_steps,
                        mfu_sample_count=args.mfu_samples, capture_after_warmup=detailed,
                        first_measured_boundary='first_cpu_step_after_synchronized_warmup' if detailed else 'CUDA_event',
                        MFU_kind='sampled estimate; separate post-window replay',
                        warmup_capture=False, normal_window_FLOPs_hooks=False,
                        mfu_reference_precision=model_spec(spec.model, MODEL_REVISIONS[spec.model], training=spec.mode=='train')['mfu_reference_precision'])
        if spec.mode == 'train' and native_zero:
            meta['model'] += (" / ZeRO-3 (adapted, no offload)" if spec.engine in {VPP2_ZERO3_ENGINE, UNSUPPORTED_MODEL_ZERO3_ENGINE}
                              else f" / ZeRO-{audit['zero_stage']} (adapted, no offload)" if spec.engine in (UNSUPPORTED_MODEL_ZERO1_ENGINE, UNSUPPORTED_MODEL_ZERO2_ENGINE)
                              else f" / native ZeRO-{audit['zero_stage']}")
            meta.update(native_zero_stage=audit['zero_stage'], native_config_sha256=audit['native_config_sha256'],
                        native_DeepSpeed_dtype_conversion=audit['native_DeepSpeed_dtype_conversion'],
                        native_training_workload='joint_video_action' if spec.model in ('vpp2', 'openwam') else 'native_training_loss',
                        flops_replay_engine='same_native_zero_unmeasured_updates_no_checkpoint_write')
            if spec.engine in {VPP2_ZERO3_ENGINE, UNSUPPORTED_MODEL_ZERO3_ENGINE}:
                for key in ('zero3_adapter_contract', 'zero3_config_sha256', 'zero3_parameter_layout_sha256'):
                    meta[key] = audit[key]
            for key in ('motus_zero_adapter_contract', 'openwam_zero_adapter_contract',
                        'vpp2_zero12_adapter_contract', 'zero_config_sha256', 'zero_parameter_layout_sha256',
                        'zero_runtime', 'deepspeed_runtime'):
                if key in audit:
                    meta[key] = audit[key]
        atomic_json(args.output_dir / "run.json", meta)
        print(f"PASS {'capacity' if args.capacity_only else 'training_window' if spec.mode == 'train' else 'inference_window'}", flush=True)
    if sampled_mode and not (light and args.mfu_samples == 0):
        args._failure_stage = 'sampled_MFU_extra_3_updates'
        from dataclasses import asdict
        from types import SimpleNamespace
        from profiler_metrics_20261012.peaks import peak_for_scope
        from .flops_replay import SampledWork, replay
        mfu_start = time.monotonic()
        hashes = {s: cpu_batch_digest(sampled_cpu[s]) for s in sampled_steps}
        sampled_cpu.clear()
        sampled = SampledWork(recording_rank)
        replay_options = ({'training_step': engine.replay_step} if spec.mode == 'train' else
                          {'prepare': prepare, 'predict': predict, 'postprocess': postprocess, 'actions': losses})
        replay(spec, sampled, dataset, collator, plan['ranks'][str(sampling_rank)], model,
               native_cfg, device, [], samples, **replay_options,
               steps=sampled_steps, input_hashes=hashes)
        mfu_end = time.monotonic()
        # The existing peak policy only needs node/UUID, no NVML monitor or trace.
        peak = peak_for_scope(SimpleNamespace(gpu_uuid=device_record['gpu_uuid'],
                              node_id=socket.gethostname()), gpu, sampled.model_spec['mfu_reference_precision'])
        atomic_json(args.output_dir / f'sampled_mfu_work_r{recording_rank}.json',
                    {'model_spec': sampled.model_spec, 'work': sampled.work,
                     'model_state': 'post-timing native model; 3 extra real updates/requests, not latency samples'})
        atomic_json(args.output_dir / f'timing_mfu_r{recording_rank}.json', {
            'rank': recording_rank, 'gpu_uuid': device_record['gpu_uuid'],
            'sample_steps': [w['step'] for w in sampled.work],
            'sample_flops': [w['flops'] for w in sampled.work],
            'step_gpu_ms': [a.elapsed_time(b) for a, b in zip(completions, completions[1:])],
            'window_gpu_ms': completions[0].elapsed_time(completions[-1]),
            'timed_updates': spec.total, 'extra_mfu_updates': len(sampled.work),
            'peak_flops_per_second': peak.flops_per_second, 'peak_reference': asdict(peak),
            'stage_seconds': {'startup': warmup_start-execution_start,
                              'warmup': measured_start-warmup_start,
                              'measured': measured_end-measured_start,
                              'mfu_extra': mfu_end-mfu_start,
                              'capture_stop': capture_stop_seconds}})
        print(f'TIMING_STAGE rank={recording_rank} mfu_done seconds={mfu_end-mfu_start:.3f}', flush=True)
    elif metrics.enabled:
        args._failure_stage = 'unmeasured_FLOPs_replay'
        if spec.engine == 'unsupported_model_native_adamw_ema': engine.prepare_flops_replay()
        from .flops_replay import replay
        replay(spec, metrics, dataset, collator, plan['ranks'][str(sampling_rank)], model,
               native_cfg, device, warmup_hashes, samples,
               **({"prepare": prepare, "predict": predict, "postprocess": postprocess, "actions": losses}
                  if spec.mode == 'inference' else
                  {'training_step': engine.replay_step} if native_zero else {}))
    # Independent inference replicas have no final collective to perform.
    # The launcher already waits for every process and validates full coverage.
    # Training replay uses its original collectives; this CPU drain avoids
    # reintroducing a short GPU timeout into non-measured teardown.
    if startup:
        startup.ready('all_work_completed')
        startup.close()
    elif spec.mode == 'train':
        dist.barrier()
    dist.destroy_process_group()


def guarded_execute(args):
    """Only true CUDA OOM produces capacity fallback authorization evidence."""
    import torch
    try:
        execute(args)
    except torch.cuda.OutOfMemoryError as error:
        from .gpu_smoke import device_memory_snapshot
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        rank = int(os.environ.get("RANK", "0"))
        recording_rank = rank if args.mode == "train" else local_rank
        from backend_identity import build_device_record
        device_record = build_device_record(recording_rank, recording_rank, local_rank)
        if getattr(args, 'random_init', False):
            from .native_random import reference
            _, digest = reference(args.checkpoint, args.model, args.seed)
        else:
            _, digest = verify_bundle(args.checkpoint, args.model, verify_payload=False)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(args.output_dir / f"capacity_r{recording_rank}.json", {
            "status": "CUDA_OOM", "capacity_only": args.capacity_only,
            "model": args.model, "engine": args.engine, "batch_size": args.batch_size,
            "rank": recording_rank, "gpu_uuid": device_record['gpu_uuid'],
            "total_memory_bytes": device_record['total_memory_bytes'],
            "gpu_name": device_record['gpu_name'],
            "checkpoint_manifest_sha256": digest, "failure_stage": getattr(args, "_failure_stage", "startup"),
            "real_completed_updates_or_requests": getattr(args, "_completed_updates_or_requests", 0),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "error": str(error), "fallback_was_started": False,
            "memory_at_failure": device_memory_snapshot()})
        raise

    except Exception as error:
        if args.capacity_only:
            rank = int(os.environ.get('RANK', '0'))
            args.output_dir.mkdir(parents=True, exist_ok=True)
            atomic_json(args.output_dir / f'capacity_error_r{rank}.json', {
                'status': 'ERROR', 'model': args.model, 'engine': args.engine,
                'rank': rank, 'batch_size': args.batch_size,
                'error_type': type(error).__name__, 'error': str(error),
                'failure_stage': getattr(args, '_failure_stage', 'startup')})
        raise


def main():
    args = parse_args()
    from profiler_metrics_20261012.runtime import metrics_main
    try:
        metrics_main(profile_io().buffered_main(guarded_execute))(args)
    except Exception:
        # PyTorch's chained sys.excepthook crashed while reporting rank 4's
        # startup exception (18660). Format the original traceback ourselves,
        # before interpreter teardown, and retain it on the persistent output.
        # No extra work or checks are performed on the successful path.
        import traceback
        rank = os.environ.get('RANK', 'unknown')
        report = traceback.format_exc()
        os.write(2, f'ORIGINAL_EXCEPTION rank={rank}\n{report}'.encode())
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / f'error_r{rank}.log').write_text(report)
        raise SystemExit(1)


if __name__ == "__main__":
    main()

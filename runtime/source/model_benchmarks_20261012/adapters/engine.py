"""Complete-replica DeepSpeed stage0 and gated ZeRO3 execution contract."""
from __future__ import annotations

import math


def engine_config(spec, *, max_grad_norm):
    stage = 3 if spec.engine == "deepspeed_zero3_no_offload" else 0
    result = {"train_micro_batch_size_per_gpu": spec.batch_size,
              "gradient_accumulation_steps": 1, "train_batch_size": spec.global_batch,
              "bf16": {"enabled": True}, "fp16": {"enabled": False},
              "gradient_clipping": float(max_grad_norm),
              "zero_optimization": {"stage": stage}, "steps_per_print": 1000000,
              "wall_clock_breakdown": False, "zero_allow_untested_optimizer": True}
    if stage == 3:
        result["zero_optimization"].update({"offload_optimizer": {"device": "none"},
            "offload_param": {"device": "none"}, "overlap_comm": False,
            "reduce_bucket_size": 50_000_000, "stage3_prefetch_bucket_size": 50_000_000,
            "stage3_param_persistence_threshold": 100_000,
            "stage3_gather_16bit_weights_on_model_save": False})
    return result


def verify_capacity_authorization(spec, evidence):
    if spec.engine != "deepspeed_zero3_no_offload":
        return
    required = {"model": spec.model, "batch_size": 1, "status": "CUDA_OOM"}
    for key, value in required.items():
        if evidence.get(key) != value:
            raise ValueError("ZeRO3 requires recorded full-replica bs1 CUDA OOM, not a generic error")
    if evidence.get("engine") not in {"torch_ddp_fp32_master", "deepspeed_stage0_full_replica"}:
        raise ValueError("Capacity failure did not come from a full-replica training engine")
    if evidence.get("checkpoint_manifest_sha256") is None or evidence.get("gpu_uuid") is None:
        raise ValueError("Capacity evidence has no exact checkpoint/GPU identity")


def state0_audit(engine, expected_trainable, *, require_states=False):
    """Inspect real master/Adam tensors, not a config's claim of no sharding."""
    if engine.zero_optimization_stage() != 0:
        raise ValueError("Engine unexpectedly partitions training state")
    wrapper = engine.optimizer
    optimizer = getattr(wrapper, "optimizer", None)
    if optimizer is None:
        raise ValueError("No native client optimizer inside DeepSpeed wrapper")
    masters = [p for group in optimizer.param_groups for p in group["params"]]
    if sum(p.numel() for p in masters) != expected_trainable:
        raise ValueError("Every rank must carry ALL trainable FP32 master weights")
    if any(str(p.dtype) != "torch.float32" or p.device.type != "musa" for p in masters):
        raise ValueError("Master state was downcast/offloaded")
    seen, state_count = 0, 0
    for parameter, state in optimizer.state.items():
        for key in ("exp_avg", "exp_avg_sq"):
            if key not in state:
                raise ValueError("Incomplete native AdamW state")
            tensor = state[key]
            if str(tensor.dtype) != "torch.float32" or tensor.device.type != "musa" or tensor.numel() != parameter.numel():
                raise ValueError("Native AdamW moment precision/device/storage changed")
            seen += tensor.numel()
        state_count += 1
    if require_states and not state_count:
        raise ValueError("No AdamW moments after the real update")
    return {"engine_class": type(engine).__name__, "optimizer_wrapper": type(wrapper).__name__,
            "client_optimizer": type(optimizer).__name__, "zero_stage": 0,
            "master_numel_per_rank": sum(p.numel() for p in masters), "AdamW_moment_numel": seen,
            "moment_parameters_observed": state_count, "master_dtype": "FP32", "offload": "none"}


def register_manual_parameter_access(deepspeed, model):
    """Register parameters that native joint drivers read outside leaf forward.

    Only directly read small modulation/frequency tables are held at the root.
    Full transformer blocks are NOT declared root-leaf (which would gather the
    entire model and undo ZeRO3). The resulting list must be verified in GPU
    capacity tests before a formal run is authorized.
    """
    result = []
    for name, parameter in model.named_parameters():
        if any(part in name.lower() for part in ("modulation", "frequencies", "freqs")):
            deepspeed.zero.register_external_parameter(model, parameter)
            result.append({"name": name, "numel": int(getattr(parameter, "ds_numel", parameter.numel()))})
    return result


def require_zero3_readiness(manifest, model):
    evidence = manifest["reconstruction"].get("zero3_build_audit", {})
    if not evidence.get("partition_construction_verified") or not evidence.get("auxiliary_complete_cpu_construction"):
        raise RuntimeError(f"{model}: partition-aware native constructor/auxiliary loading not GPU-verified; cannot deploy ZeRO3 from a JSON stage flag alone")
    return evidence


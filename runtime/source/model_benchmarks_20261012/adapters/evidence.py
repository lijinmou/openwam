"""Native-workload proof, separate from timing parser/schema correctness."""
from __future__ import annotations

import json
import math
from .contract import (NATIVE_ZERO_ENGINES, VPP2_ZERO3_ENGINE, UNSUPPORTED_MODEL_ZERO3_ENGINE,
                       UNSUPPORTED_MODEL_ZERO1_ENGINE, UNSUPPORTED_MODEL_ZERO2_ENGINE, MOTUS_ZERO_ENGINES,
                       OPENWAM_ZERO_ENGINES, VPP2_ZERO1_ENGINE, VPP2_ZERO2_ENGINE)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def validate_native_evidence(output, metadata, *, inference=False, capacity_only=False):
    if metadata.get('model_key') == 'minimax_h3':
        if inference:
            from .h3_inference import validate_h3_inference
            return validate_h3_inference(output, metadata)
        from .h3_profile import validate_h3_evidence
        if inference or capacity_only:
            raise ValueError('H3 integration currently validates detailed training only')
        return validate_h3_evidence(output, metadata)
    if capacity_only and (inference or metadata.get('synthetic_fixture')
            or metadata.get('profile') is not False or metadata.get('steps') not in (2, 6)
            or metadata.get('warmup_steps') != 1):
        raise ValueError('Capacity evidence is two or six real training updates without profiling')
    if metadata.get("synthetic_fixture"):
        # Regression fixtures exerciseoldstatistic/plot algorithms, notnativeGPU.
        return {"native_workload_validated": False, "synthetic_fixture": True}
    count = int(metadata["total_requests"] if inference else metadata["steps"])
    warmup = int(metadata["warmup_requests"] if inference else metadata["warmup_steps"])
    batch = int(metadata["batch_size_per_replica"] if inference else metadata["batch_size_per_rank"])
    ranks = range(8) if inference else range(metadata["node_rank"] * 8, (metadata["node_rank"] + 1) * 8)
    devices, first_shapes = [], []
    for rank in ranks:
        inputs = json.loads((output / f"{'inputs' if inference else 'samples'}_r{rank}.json").read_text())
        records = read_jsonl(output / f"requests_r{rank}.jsonl") if inference else inputs["steps"]
        if inputs.get("rank") != rank or [r["step"] for r in records] != list(range(count)):
            raise ValueError(f"Native input evidence missing/duplicated/reordered: rank{rank}")
        hashes = inputs.get("warmup_batch_hashes", [])
        if len(hashes) != min(4, warmup) or any(len(h) != 64 for h in hashes):
            raise ValueError("No actual CPU warmup batch hashes; replay plan alone is not input verification")
        for record in records:
            if (record.get("rank") != rank or len(record.get("sample_ids", [])) != batch
                    or len(record.get("source_evidence", [])) != batch
                    or not all(record["source_evidence"]) or "epoch" not in record):
                raise ValueError("Native actual source/episode/frame evidence missing")
        capacity = json.loads((output / f"capacity_r{rank}.json").read_text())
        if (capacity.get("status") != "PASS" or bool(capacity.get("capacity_only")) != capacity_only
                or capacity.get("real_completed_updates_or_requests") != count
                or capacity.get("batch_size") != batch
                or capacity.get("checkpoint_manifest_sha256") != metadata["checkpoint_manifest_sha256"]):
            raise ValueError("Native formal workload did not complete unchanged capacity/config")
        device = json.loads((output / f"device_r{rank}.json").read_text())
        if not device.get("gpu_uuid") or capacity.get("gpu_uuid") != device["gpu_uuid"]:
            raise ValueError("Native GPU identity absent/mismatched")
        devices.append(device["gpu_uuid"])
        audit = json.loads((output / f"engine_audit_r{rank}.json").read_text())
        if not inference:
            losses = json.loads((output / f"losses_r{rank}.json").read_text())
            if len(losses) != count or not all(math.isfinite(v) for v in losses):
                raise ValueError("Native training loss count/finite validation failed")
            engine = metadata.get('parallel_mode')
            # Historical native-stage results keep their original validator;
            # new adapters must carry the model-specific contract, not relabel an old run.
            validator = None
            if engine in MOTUS_ZERO_ENGINES and (engine != NATIVE_ZERO_ENGINES['motus'] or 'motus_zero_adapter_contract' in audit):
                from .motus_zero_policy import validate_profile_audit as validator
            elif engine in OPENWAM_ZERO_ENGINES and (engine != NATIVE_ZERO_ENGINES['openwam'] or 'openwam_zero_adapter_contract' in audit):
                from .openwam_zero_policy import validate_profile_audit as validator
            elif engine in (VPP2_ZERO1_ENGINE, VPP2_ZERO2_ENGINE) and (engine == VPP2_ZERO2_ENGINE or 'vpp2_zero12_adapter_contract' in audit):
                from .vpp2_zero12_policy import validate_profile_audit as validator
            if validator is not None:
                if capacity.get('engine') != engine:
                    raise ValueError('Capacity evidence belongs to another engine')
                validator(audit, metadata)
            elif engine in (UNSUPPORTED_MODEL_ZERO1_ENGINE, UNSUPPORTED_MODEL_ZERO2_ENGINE):
                from .unsupported_model_zero12 import validate_profile_audit
                if capacity.get('engine') != metadata['parallel_mode']:
                    raise ValueError('Capacity evidence belongs to another engine')
                validate_profile_audit(audit, metadata)
            elif metadata.get('parallel_mode') == UNSUPPORTED_MODEL_ZERO3_ENGINE:
                from .unsupported_model_zero3_policy import validate_profile_audit
                if capacity.get('engine') != UNSUPPORTED_MODEL_ZERO3_ENGINE:
                    raise ValueError('Capacity evidence belongs to another engine')
                validate_profile_audit(audit, metadata)
            elif metadata.get('parallel_mode') == VPP2_ZERO3_ENGINE:
                from .vpp2_zero3_policy import validate_profile_audit
                if capacity.get('engine') != VPP2_ZERO3_ENGINE:
                    raise ValueError('Capacity evidence belongs to another engine')
                validate_profile_audit(audit, metadata)
            elif metadata.get('parallel_mode') in NATIVE_ZERO_ENGINES.values():
                from .native_zero_common import validate_profile_audit
                if capacity.get('engine') != metadata['parallel_mode']:
                    raise ValueError('Capacity evidence belongs to another native engine')
                validate_profile_audit(audit, metadata)
            elif (audit.get("zero_stage") != 0 or audit.get("offload") != "none"
                    or audit.get("master_numel_per_rank") != metadata["trainable_parameter_count"]
                    or audit.get("AdamW_moment_numel") <= 0 or audit.get("master_dtype") != "FP32"):
                raise ValueError("Native full-replica/FP32 master AdamW audit failed")
        else:
            if any(r.get('action_finite') is not True for r in records):
                raise ValueError('Native action finite-output evidence missing/failed')
            shapes = [r.get("action_shape") for r in records]
            if not shapes or not shapes[0] or any(s != shapes[0] for s in shapes):
                raise ValueError("Native action output shape changed across requests")
            first_shapes.append(shapes[0])
    if len(set(devices)) != len(devices):
        raise ValueError("More than one local rank mapped to the same physical GPU")
    if inference and any(shape != first_shapes[0] for shape in first_shapes):
        raise ValueError("Native action output shape differs across replicas")
    result = {"native_workload_validated": True, "physical_gpus": len(devices),
            "actual_input_records": len(devices) * count, "actual_cpu_warmup_hashes_per_rank": min(4, warmup),
            "training_loss_finite": not inference, "not_a_prediction_quality_test": True}
    if capacity_only:
        result['capacity_only'] = True
    return result

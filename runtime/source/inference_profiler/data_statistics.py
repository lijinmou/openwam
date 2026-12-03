"""DataLoader metrics in exactly the training worker accounting convention."""
from __future__ import annotations

import json
from pathlib import Path


def worker_totals(workers, measured_steps, batch_size):
    if not workers or measured_steps <= 0 or batch_size <= 0:
        raise ValueError("Invalid worker population or measurement window")
    cpu = sum(w["worker_cpu_run_ms"] for w in workers)
    batches = sum(w["fetch_count"] for w in workers)
    if batches < 0:
        raise ValueError("Negative observed DataLoader batches")
    return {
        "worker_count": len(workers), "observed_batches": batches,
        "worker_cpu_run_per_worker_step_ms": cpu / len(workers) / measured_steps,
        "worker_wait_per_worker_step_ms": sum(w["no_observed_work_ms"] for w in workers) / len(workers) / measured_steps,
        "cpu_run_per_observed_batch_ms": cpu / batches if batches else None,
        "cpu_run_per_observed_sample_ms": cpu / batches / batch_size if batches else None,
        "observed_batch_average_reason": None if batches else "all_fetches_outside_measured_window_due_to_prefetch",
        "normalization": "mean per single worker per measured step (NOT sum of workers, NOT P50/P95); "
                         "per-sample uses observed prefetched batches, with boundary clipping matching training",
    }


def summarize_data(output_dir: Path, run: dict, trace_tools):
    if run.get("input_mode") != "training_dataset":
        return {"comparable": False, "reason": "legacy service replay does not execute training DataLoader"}
    world, steps = int(run["world_size"]), int(run["measure_requests"])
    warmup, total = int(run["warmup_requests"]), int(run["total_requests"])
    windows, waits = {}, []
    for rank in range(world):
        records = trace_tools.read_jsonl(output_dir / f"main_r{rank}.jsonl")
        windows[rank] = [{"rank": rank, "step": r["step"], "phase": "cpu_step",
                          "start": r["start_ns"], "end": r["end_ns"]}
                         for r in records if r["phase"] == "cpu_step"]
        nexts = [r for r in records if r["phase"] == "cpu_batch_next" and warmup <= r["step"] < total]
        if {r["step"] for r in nexts} != set(range(warmup, total)) or len(nexts) != steps:
            raise ValueError(f"rank {rank}: missing/duplicate DataLoader timing")
        waits.extend({"rank": rank, "step": r["step"],
                      "cpu_batch_wait_proxy_ms": max(0, r["end_ns"] - r["start_ns"] - r["thread_cpu_ns"]) / 1e6}
                     for r in nexts)
        samples = trace_tools.read_jsonl(output_dir / f"requests_r{rank}.jsonl")
        if len(samples) != total or {s["step"] for s in samples} != set(range(total)):
            raise ValueError(f"rank {rank}: incomplete sample evidence")
        if any(len(s.get("sample_ids", [])) != run["batch_size_per_replica"] or "epoch" not in s for s in samples):
            raise ValueError(f"rank {rank}: invalid sample IDs/epoch")
    # Both records use perf_counter_ns on the same host. No Nsight clock
    # conversion is needed here; the training window/clipping algorithm is reused.
    fake_trace = {"rank_pid": {r: r for r in range(world)}, "nvtx_by_thread": windows}
    workers = trace_tools.summarize_workers(output_dir, fake_trace, {r: 0 for r in range(world)}, warmup, total)
    expected = {(r, w) for r in range(world) for w in range(run["num_workers_per_rank"])}
    if {(w["rank"], w["worker"]) for w in workers} != expected or len(workers) != len(expected):
        raise ValueError("Missing or unexpected DataLoader worker records")
    result = {"comparable": True, "contract": run["data_pipeline_contract"],
              "scope": run["data_work_scope"],
              **worker_totals(workers, steps, run["batch_size_per_replica"])}
    trace_tools.write_csv(output_dir / "data_batch_wait.csv", waits)
    trace_tools.write_csv(output_dir / "data_processing_table.csv", [{
        "DataLoader CPU运行/步均值（单worker）ms": result["worker_cpu_run_per_worker_step_ms"],
        "DataLoader 等待/步均值（单worker）ms": result["worker_wait_per_worker_step_ms"],
        "DataLoader CPU运行/实际batch均值ms": result["cpu_run_per_observed_batch_ms"],
        "DataLoader CPU运行/样本均值ms": result["cpu_run_per_observed_sample_ms"],
    }])
    (output_dir / "data_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result

"""Validate all node rows, then call old max/mean aggregation and plot outputs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
from .contract import validate_rows, validate_workers, validate_node_metadata
from .legacy import training_tools, inference_tools
from .summarize import label_training_artifacts, training_tables, inference_sheet_tables
from .evidence import validate_native_evidence


def csv_rows(path):
    with path.open(newline="") as stream:
        source = list(csv.DictReader(stream))
    ints = {"rank", "step", "worker", "fetch_count", "gpu_unassigned_event_count"}
    return [{key: (value if key == "wait_cause" else int(value) if key in ints else float(value))
             for key, value in row.items()} for row in source]


def merge_training(nodes, output):
    if output.exists():
        raise FileExistsError(output)
    metas = [json.loads((node / "run.json").read_text()) for node in nodes]
    validate_node_metadata(metas)
    meta = dict(metas[0])
    if len(nodes) != meta["node_count"] or {m["node_rank"] for m in metas} != set(range(len(nodes))):
        raise ValueError("Missing/duplicate node identities")
    rows, workers = [], []
    for node, info in zip(nodes, metas):
        validate_native_evidence(node, info)
        ranks = range(info["node_rank"] * 8, (info["node_rank"] + 1) * 8)
        part = csv_rows(node / "per_step.csv")
        ws = csv_rows(node / "worker_summary.csv")
        validate_rows(part, ranks, meta["warmup_steps"], meta["steps"])
        validate_workers(ws, ranks, meta["num_workers_per_rank"])
        rows.extend(part)
        workers.extend(ws)
    validate_rows(rows, range(meta["world_size"]), meta["warmup_steps"], meta["steps"])
    validate_workers(workers, range(meta["world_size"]), meta["num_workers_per_rank"])
    output.mkdir(parents=True)
    meta.update(hosts=[m["host"] for m in metas], node_sources=[str(n) for n in nodes])
    (output / "run.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    shared = training_tools()
    # per_step.csv from model adapters already names its unit as samples.
    parser_rows = []
    for row in rows:
        row = dict(row)
        row["tokens_per_step_rank"] = row.pop("samples_per_step_rank", meta["batch_size_per_rank"])
        parser_rows.append(row)
    shared.write_csv(output / "per_step.csv", sorted(parser_rows, key=lambda r: (r["rank"], r["step"])))
    shared.write_csv(output / "worker_summary.csv", sorted(workers, key=lambda r: (r["rank"], r["worker"])))
    shared.write_summary(output, parser_rows, workers, meta)
    from profiler_metrics_20261012.integration import merge_extended_metrics
    merge_extended_metrics(nodes, output, expected_physical_gpus=meta['world_size'])
    for node in nodes:
        for pattern in ("timeline_rank0.svg", "samples_r*.json", "cuda_steps_r*.json", "losses_r*.json",
                        "capacity_r*.json", "engine_audit_r*.json", "device_r*.json",
                        "local_shard_r*.json", "h3_result_r*.json"):
            for path in node.glob(pattern):
                target = output / path.name
                if target.exists():
                    raise ValueError(f"Duplicate published artifact {path.name}")
                shutil.copy2(path, target)
    report = label_training_artifacts(output, meta)
    training_tables(output, report, workers)
    (output / "validated.json").write_text(json.dumps({"validated": True, "rank_steps": len(rows),
                "workers": len(workers), "reduction": "global_per_step_max_mean_then_quantiles"}, indent=2))
    return report


def merge_inference(nodes, output):
    if len(nodes) != 2:
        raise ValueError("Existing inference multinode merger is precisely 2x8")
    # Native independent nodes use the exact local-rank0..7 old convention.
    # Extra checkpoint and replay identities must match in addition to its
    # existing comparability keys, not merely input_mode.
    metas = [json.loads((node / "run.json").read_text()) for node in nodes]
    for node, metadata in zip(nodes, metas):
        validate_native_evidence(node, metadata, inference=True)
    for key in ("checkpoint_manifest_sha256", "replay_plan_sha256", "git_commit", "workload_sha256"):
        if not metas[0].get(key) or metas[0][key] != metas[1].get(key):
            raise ValueError(f"Inference node identities differ: {key}")
    from .legacy import load_module
    import sys
    # Standalone merge processes have not run the per-node summarizer, whose
    # import setup was accidentally required by the original implementation.
    inference_tools()
    shared = load_module("new_model_legacy_inference_merge", "inference_profiler/merge_multinode.py")
    original = sys.argv
    try:
        sys.argv = [shared.__file__, *(str(n) for n in nodes), str(output),
                    "--warmup", str(metas[0]["warmup_requests"]),
                    "--measured", str(metas[0]["measure_requests"])]
        shared.main()
    finally:
        sys.argv = original
    report = json.loads((output / "summary.json").read_text())
    # The legacy merger globalizes request rows but does not know the new
    # native checkpoint/capacity proofs. Retain exact local identities under
    # their explicit node, rather than renaming JSON filenames while leaving
    # ambiguous local rank fields inside them.
    proofs = []
    for node, metadata in zip(nodes, metas):
        proof_dir = output / "native_evidence" / f"node{metadata['node_rank']}"
        proof_dir.mkdir(parents=True)
        shutil.copy2(node / "run.json", proof_dir / "run.json")
        for pattern in ("inputs_r*.json", "capacity_r*.json", "engine_audit_r*.json", "device_r*.json",
                        "native_validated.json"):
            for path in node.glob(pattern):
                shutil.copy2(path, proof_dir / path.name)
        proofs.append({"node_rank": metadata["node_rank"], "path": str(proof_dir.relative_to(output)),
                       "local_ranks": list(range(8)), "global_sampling_ranks": list(range(metadata["node_rank"] * 8,
                                                                                (metadata["node_rank"] + 1) * 8))})
    (output / "native_evidence.json").write_text(json.dumps({"nodes": proofs,
        "measured_requests": 16 * (metas[0]["total_requests"] - metas[0]["warmup_requests"]),
        "synthetic_fixture": bool(metas[0].get("synthetic_fixture")),
        "rank_mapping": "exact local proof under node; global per_request and requests filenames"}, indent=2))
    if metas[0].get('model_key') == 'minimax_h3':
        from profiler_metrics_20261012.integration import merge_extended_metrics
        merge_extended_metrics(nodes, output, expected_physical_gpus=16)
    inference_sheet_tables(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("train", "inference"), required=True)
    args = parser.parse_args()
    (merge_training if args.mode == "train" else merge_inference)(args.nodes, args.output_dir)


if __name__ == "__main__":
    main()

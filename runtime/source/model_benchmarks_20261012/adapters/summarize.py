"""New names only; statistics and SVG geometry are the old implementations."""
from __future__ import annotations

import argparse
import csv
import html
import json
import os
from pathlib import Path
import shutil
from .contract import TRAIN_COLUMNS, INFERENCE_COLUMNS, validate_rows, validate_workers
from .legacy import training_tools, inference_tools
from .evidence import validate_native_evidence


def append_efficiency_columns(output, filenames, layout_name):
    """Append overall metrics after the existing image, never move old columns."""
    from profiler_metrics_20261012.integration import OVERALL_COLUMNS
    path = output / 'extended_metrics.json'
    if not path.is_file():
        return
    report = json.loads(path.read_text())
    from profiler_metrics_20261012.integration import publication_columns
    extra = publication_columns(report)['headers']
    values = [report['overall_metrics'][key]['value'] for key, _ in OVERALL_COLUMNS]
    for filename in filenames:
        table_path = output / filename
        with table_path.open(newline='') as source:
            rows = list(csv.reader(source))
        if rows[0][-len(extra):] == extra:
            continue
        rows[0].extend(extra)
        rows[1].extend('N/A' if v is None else v for v in values)
        rows[2].extend([''] * len(extra))
        with table_path.open('w', newline='') as stream:
            csv.writer(stream).writerows(rows)
    layout_path = output / layout_name
    layout = json.loads(layout_path.read_text())
    precision=report['overall_metrics']['mfu_pct'].get('evidence',{}).get('peak_reference_precisions',[])
    layout.update(overall_columns=extra, overall_values_merge_rows=2,
                  GPU_util_curve=False, MFU_precision_note='FP32 原生推理、FP32 理论峰值参考' if precision==['fp32'] else '混合精度、BF16 非稀疏理论峰值参考')
    layout_path.write_text(json.dumps(layout, indent=2, ensure_ascii=False))


def label_training_artifacts(output, metadata):
    label = metadata["model"]
    for path in output.glob("timeline_rank*.svg"):
        path.write_text(path.read_text().replace("Qwen3-8B rank", html.escape(label) + " rank"))
    markdown = output / "summary.md"
    if markdown.exists():
        markdown.write_text(markdown.read_text().replace("Qwen3-8B", label))
    report_path = output / "summary.json"
    report = json.loads(report_path.read_text())
    # The old parser uses seq_len=1 as its robot-sample accounting unit.
    report["metrics"]["samples_per_second"] = report["metrics"].pop("tokens_per_second")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    csv_path = output / "per_step.csv"
    csv_path.write_text(csv_path.read_text().replace("tokens_per_step_rank", "samples_per_step_rank"))
    return report


def training_tables(output, report, workers):
    meta, metrics = report["metadata"], report["metrics"]
    count = meta["steps"] - meta["warmup_steps"]
    if not workers:
        raise ValueError("DataLoader worker values need actual worker evidence")
    data = {
        "worker_cpu_run_per_worker_step_ms": sum(w["worker_cpu_run_ms"] for w in workers) / len(workers) / count,
        "worker_wait_per_worker_step_ms": sum(w["no_observed_work_ms"] for w in workers) / len(workers) / count,
    }
    for reduction, filename in (("max", "table.csv"), ("mean", "table_mean.csv")):
        table = [[name for name, _ in TRAIN_COLUMNS]]
        for quantile in ("p50", "p95"):
            row = [meta["gpu_name"] + " / " + meta["model"], f"{meta['node_count']} * 8",
                   meta["world_size"] * meta["batch_size_per_rank"],
                   f"{'最慢' if reduction == 'max' else '平均'}device {quantile.upper()}"]
            for _, field in TRAIN_COLUMNS[4:-1]:
                if field in data:
                    row.append(data[field])
                else:
                    row.append(metrics[field][f"rank_{reduction}_{quantile}_ms"])
            table.append(row + ["timeline_rank0.svg"])
        with (output / filename).open("w", newline="") as stream:
            csv.writer(stream).writerows(table)
    (output / "table_layout.json").write_text(json.dumps({
        "headers": [name for name, _ in TRAIN_COLUMNS], "rows_per_experiment": 2,
        "row_height_px": 27, "timeline_column": "V", "timeline_merge_rows": 2,
        "legacy_metric_columns_unchanged": True,
        "communication_classification_note": "Optimizer-phase parameter AllGather remains Other under the unchanged legacy phase-based categories; included in NCCL total and shown as AllGather on the timeline.",
    }, ensure_ascii=False, indent=2))
    append_efficiency_columns(output, ('table.csv', 'table_mean.csv'), 'table_layout.json')


def summarize_training(output, sqlite, *, timeline_steps=10, parser_workers=4):
    from profiler_metrics_20261012.postprocess import PhaseRecorder
    from .parser_parallel import compute_training_rows
    recorder = PhaseRecorder(output)
    shared = training_tools()
    metadata = json.loads((output / "run.json").read_text())
    native_validation = recorder.call('native_evidence', validate_native_evidence, output, metadata)
    trace = recorder.call('load_trace', shared.load_trace, sqlite)
    recorder.data['counts'].update(ranks=len(trace['rank_pid']),
        gpu_events=sum(map(len, trace['gpu_events'].values())))
    offsets = recorder.call('clock_alignment', shared.host_clock_alignment, trace, output)
    warmup, total = metadata["warmup_steps"], metadata["steps"]
    ranks = sorted(trace["rank_pid"])
    start_rank = metadata["node_rank"] * 8
    if ranks != list(range(start_rank, start_rank + 8)):
        raise ValueError("Node trace must cover exactly its eight global ranks")
    rows = recorder.call('step_accounting', compute_training_rows, trace, output, warmup, total,
                         metadata['batch_size_per_rank'], workers=parser_workers,
                         diagnostics=recorder.data['counts'])
    reference = os.environ.get('NEW_MODEL_PARSER_REFERENCE_ARCHIVE')
    if reference:
        from .parser_reference import compare_training
        recorder.call('reference_accounting_validation_only', compare_training, Path(reference),
                      os.environ['NEW_MODEL_PARSER_REFERENCE_SHA256'], trace, output, metadata, rows)
    workers = recorder.call('worker_statistics', shared.summarize_workers, output, trace, offsets, warmup, total)
    with recorder.phase('coverage_and_summary'):
        validate_rows(rows, ranks, warmup, total)
        validate_workers(workers, ranks, metadata["num_workers_per_rank"])
        shared.write_summary(output, rows, workers, metadata)
    from profiler_metrics_20261012.integration import process_node_metrics
    recorder.call('extended_metrics', process_node_metrics, output, trace, offsets, metadata, sqlite_path=sqlite)
    report = label_training_artifacts(output, metadata)
    training_tables(output, report, workers)
    (output / 'statistics_ready.json').write_text(json.dumps({
        'rank_step_rows': len(rows), 'validated': False,
        'note': 'Numerical outputs saved; plotting and final verification are still required'}))
    for rank in ranks:
        recorder.call(f'timeline_rank{rank}', shared.make_svg, trace, output,
                      rank, warmup, total, offsets[rank], timeline_steps)
        path = output / f'timeline_rank{rank}.svg'
        path.write_text(path.read_text().replace('Qwen3-8B rank', html.escape(metadata['model']) + ' rank'))
    # The unchanged verifier checks interval union/category identities and
    # unassigned CUDA events as well as row count. A zero invented category is
    # not accepted merely because overall coverage exists.
    import subprocess
    import sys
    recorder.call('final_verification', subprocess.run,
                  [sys.executable, str(shared.Path(shared.__file__).parent / "verify_profile.py"),
                   str(output), "--node-local"], check=True)
    (output / "native_validated.json").write_text(json.dumps(native_validation, indent=2))
    recorder.complete()
    return report


def summarize_inference(output, sqlite, *, parser_workers=4):
    """Invoke the exact inference summarizer, including its CPU/data semantics.

    Independent inference nodes retain local rank0..7, matching existing files.
    Global sampling rank is retained separately in request input evidence.
    """
    import sys
    metadata = json.loads((output / "run.json").read_text())
    native_validation = validate_native_evidence(output, metadata, inference=True)
    shared = inference_tools()
    # Minimal capture records the same real host spans without NVTX. Reuse
    # the already-supported direct-host decoder; inference accounting stays old.
    import sqlite3
    with sqlite3.connect(f'file:{sqlite}?mode=ro',uri=True) as database:
        tables={r[0] for r in database.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if 'HOST_PHASE_EVENTS' in tables:
        shared.trace_tools=training_tools()
    original = sys.argv
    try:
        sys.argv = [shared.__file__, "--output-dir", str(output), "--sqlite", str(sqlite),
                    '--parser-workers', str(parser_workers)]
        shared.main()
    finally:
        sys.argv = original
    report = json.loads((output / "summary.json").read_text())
    inference_sheet_tables(output, report)
    (output / "native_validated.json").write_text(json.dumps(native_validation, indent=2))
    return report


def inference_sheet_tables(output, report):
    """Prepare currentA:Q publication columns without losing legacy detailCSV."""
    metadata, data = report["metadata"], report["data_processing"]
    if not data.get("comparable"):
        raise ValueError("New native model inference requires the actual training DataLoader boundary")
    for reduction, filename in (("slowest_replica_per_request", "sheet_table.csv"),
                                 ("mean_replica_per_request", "sheet_table_mean.csv")):
        table = [[name for name, _ in INFERENCE_COLUMNS]]
        for quantile in ("p50", "p95"):
            row = [metadata["gpu_name"] + " / " + metadata["model"], f"{metadata['node_count']} * 8",
                   metadata["batch_size_per_replica"],
                   f"{'最慢' if reduction.startswith('slowest') else '平均'}device {quantile.upper()}"]
            for _, key in INFERENCE_COLUMNS[4:-1]:
                row.append(data[key] if key.startswith("worker_") else report["metrics"][reduction][key][quantile])
            table.append(row + ["timeline_rank0.svg"])
        with (output / filename).open("w", newline="") as stream:
            csv.writer(stream).writerows(table)
    (output / "sheet_table_layout.json").write_text(json.dumps({
        "headers": [name for name, _ in INFERENCE_COLUMNS], "rows_per_experiment": 2,
        "row_height_px": 27, "timeline_column": "Q", "timeline_merge_rows": 2,
        "legacy_detailed_table_preserved": "table.csv",
    }, ensure_ascii=False, indent=2))
    append_efficiency_columns(output, ('sheet_table.csv', 'sheet_table_mean.csv'), 'sheet_table_layout.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sqlite", type=Path, required=True)
    parser.add_argument("--mode", choices=("train", "inference"), required=True)
    parser.add_argument('--parser-workers', type=int, choices=range(1, 9),
                        default=int(os.environ.get('PROFILER_PARSER_WORKERS', '4')))
    args = parser.parse_args()
    (summarize_training if args.mode == "train" else summarize_inference)(
        args.output_dir, args.sqlite, parser_workers=args.parser_workers)


if __name__ == "__main__":
    main()

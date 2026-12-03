"""Summarize Qwen and UNSUPPORTED_LEGACY inference with identical request-level metrics."""

from __future__ import annotations

import argparse
import csv
import html
import json
import gc
import multiprocessing
import os
import sys
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

COMMON = Path(__file__).resolve().parents[1] / "unsupported_legacy_mem_train_profiler" / "profiler" / "qwen_common"
sys.path.insert(0, str(COMMON))
import summarize_profile as trace_tools  # noqa: E402
from data_statistics import summarize_data
import metrics_bootstrap
from profiler_metrics_20261012.integration import process_node_metrics
from profiler_metrics_20261012.postprocess import (
    PhaseRecorder, RectDeduplicator, acyclic_interval_work,
    union_duration, union_difference_duration, available_memory_bytes,
)

# Reuse the tested training trace decoder; inference has different phase names.
trace_tools.PHASES.update({"cpu_input", "cpu_forward", "cpu_output"})

METRICS = [
    ("total_ms", "总时间"),
    ("cpu_input_ms", "输入预处理"),
    ("cpu_output_ms", "输出后处理"),
    ("queue_wait_ms", "请求排队等待"),
    ("cpu_main_run_ms", "CPU活跃时间"),
    ("cpu_cuda_sync_api_ms", "CUDA同步等待"),
    ("cpu_main_non_cpu_inside_compute_ms", "计算阶段非CPU"),
    ("gpu_forward_ms", "前向"),
    ("comm_gpu_ms", "NCCL总时长"),
    ("comm_forward_allgather_ms", "前向AllGather"),
    ("comm_broadcast_ms", "Broadcast"),
    ("comm_reduce_scatter_ms", "ReduceScatter"),
    ("comm_allreduce_ms", "AllReduce"),
    ("comm_other_ms", "其他"),
    ("comm_uncovered_compute_ms", "未被计算掩盖"),
]
TABLE_HEADERS = ["服务器", "卡数", "每次请求数据", "统计口径", *(label for _, label in METRICS), "时间轴可视化"]
TABLE_GROUPS = [
    {"name": "输入／输出 CPU", "start_column": "F", "end_column": "G"},
    {"name": "推理主线程", "start_column": "H", "end_column": "K"},
    {"name": "gpu时间", "start_column": "L", "end_column": "L"},
    {"name": "nccl时间", "start_column": "M", "end_column": "S"},
]


def ns_ms(value: int | float) -> float:
    return round(value / 1_000_000, 3)


class IntervalUnionIndex:
    """Union intervals once; answer window overlaps without rescanning the trace."""

    def __init__(self, intervals: list[tuple[int, int]]) -> None:
        union = trace_tools.merged(intervals)
        self.starts = [start for start, _ in union]
        self.ends = [end for _, end in union]
        self.prefix = [0]
        for start, end in union:
            self.prefix.append(self.prefix[-1] + end - start)

    def _duration_before(self, timestamp: int) -> int:
        index = bisect_right(self.starts, timestamp) - 1
        if index < 0:
            return 0
        return self.prefix[index] + max(0, min(timestamp, self.ends[index]) - self.starts[index])

    def duration_within(self, start: int, end: int) -> int:
        if end <= start:
            return 0
        return self._duration_before(end) - self._duration_before(start)


def collective_type(event: dict) -> str:
    name = str(event.get("name", "")).lower().replace("_", "")
    if "allgather" in name:
        return "allgather"
    if "broadcast" in name:
        return "broadcast"
    if "reducescatter" in name:
        return "reduce_scatter"
    if "allreduce" in name:
        return "allreduce"
    return "other"


def index_nvtx(trace: dict) -> dict[tuple[int, int], dict[str, dict]]:
    result = defaultdict(dict)
    for ranges in trace["nvtx_by_thread"].values():
        for item in ranges:
            if "step" in item:
                key = (item["rank"], item["step"])
                if item["phase"] in result[key]:
                    raise ValueError(f"Duplicate NVTX phase {key} {item['phase']}")
                result[key][item["phase"]] = item
    return result


def compute_request_rows(output_dir: Path, trace: dict | None, *, ranks=None) -> list[dict]:
    run = json.loads((output_dir / "run.json").read_text(encoding="utf-8"))
    world = int(run["world_size"])
    warmup, total = int(run["warmup_requests"]), int(run["total_requests"])
    if total != warmup + int(run["measure_requests"]):
        raise ValueError("Inconsistent request counts")
    nvtx = index_nvtx(trace) if trace is not None else {}
    rows = []
    for rank in (range(world) if ranks is None else ranks):
        host = trace_tools.read_jsonl(output_dir / f"main_r{rank}.jsonl")
        by_step = defaultdict(dict)
        for item in host:
            if item["phase"] in by_step[item["step"]]:
                raise ValueError(f"Duplicate host phase rank={rank}, request={item['step']}")
            by_step[item["step"]][item["phase"]] = item
        # Sampled detail runs deliberately omit uncaptured warmup host spans.
        # Keep exact coverage (not a subset check) for the declared window.
        first_recorded = warmup if run.get("capture_after_warmup") is True else 0
        if set(by_step) != set(range(first_recorded, total)):
            raise ValueError(f"rank {rank}: incomplete request coverage")
        gpu_events = defaultdict(list)
        sync_index = None
        if trace is not None:
            if rank not in trace["rank_pid"]:
                raise ValueError(f"rank {rank}: missing Nsight process")
            sync_index = IntervalUnionIndex(trace["sync_events"].get(rank, []))
            for event in trace["gpu_events"].get(rank, []):
                if event["step"] is not None:
                    gpu_events[event["step"]].append(event)
        for step in range(warmup, total):
            phases = by_step[step]
            required = {"cpu_step", "cpu_input", "cpu_forward", "cpu_output"}
            if run.get("input_mode") == "training_dataset":
                required.add("cpu_batch_next")
            if set(phases) != required:
                raise ValueError(f"rank {rank}, request {step}: phases={set(phases)}")
            whole, inp, forward, out = (phases[key] for key in
                                        ("cpu_step", "cpu_input", "cpu_forward", "cpu_output"))
            if not (whole["start_ns"] <= inp["start_ns"] < inp["end_ns"] <= forward["start_ns"]
                    < forward["end_ns"] <= out["start_ns"] < out["end_ns"] <= whole["end_ns"]):
                raise ValueError(f"rank {rank}, request {step}: invalid phase order")
            if "cpu_batch_next" in phases:
                batch_phase = phases["cpu_batch_next"]
                if not (inp["start_ns"] <= batch_phase["start_ns"] < batch_phase["end_ns"] <= inp["end_ns"]):
                    raise ValueError(f"rank {rank}, request {step}: DataLoader timing outside input phase")
            row = {
                "rank": rank, "request": step,
                "total_ms": ns_ms(whole["end_ns"] - whole["start_ns"]),
                "cpu_input_ms": ns_ms(inp["thread_cpu_ns"]),
                "cpu_output_ms": ns_ms(out["thread_cpu_ns"]),
                # Closed-loop load generator: there is no arrival queue.
                "queue_wait_ms": 0.0,
                "cpu_main_run_ms": ns_ms(whole["thread_cpu_ns"]),
                "cpu_main_non_cpu_inside_compute_ms": ns_ms(max(
                    0, forward["end_ns"] - forward["start_ns"] - forward["thread_cpu_ns"])),
            }
            if trace is None:
                row.update({key: None for key, _ in METRICS if key not in row})
            else:
                ranges = nvtx.get((rank, step), {})
                if "cpu_step" not in ranges or "cpu_forward" not in ranges:
                    raise ValueError(f"rank {rank}, request {step}: missing NVTX boundaries")
                start, end = ranges["cpu_step"]["start"], ranges["cpu_step"]["end"]
                assert sync_index is not None
                selected = [event for event in gpu_events[step]
                            if event["end"] > start and event["start"] < end]
                compute = trace_tools.clipped(
                    [(e["start"], e["end"]) for e in selected
                     if e["type"] == "kernel" and e["phase"] == "cpu_forward"
                     and e["category"] != "comm"], start, end)
                comm = trace_tools.clipped(
                    [(e["start"], e["end"]) for e in selected if e["category"] == "comm"],
                    start, end)
                # Classify communication once, not five complete event scans.
                buckets = {key: [] for key in
                           ("allgather", "broadcast", "reduce_scatter", "allreduce", "other")}
                for e in selected:
                    if e["category"] != "comm":
                        continue
                    category = collective_type(e)
                    if category == "allgather" and e["phase"] != "cpu_forward":
                        category = "other"
                    buckets[category].append((e["start"], e["end"]))
                by_type = {key: trace_tools.clipped(value, start, end)
                           for key, value in buckets.items()}
                row.update({
                    "cpu_cuda_sync_api_ms": ns_ms(sync_index.duration_within(start, end)),
                    "gpu_forward_ms": ns_ms(union_duration(compute)),
                    "comm_gpu_ms": ns_ms(union_duration(comm)),
                    "comm_forward_allgather_ms": ns_ms(union_duration(by_type["allgather"])),
                    "comm_broadcast_ms": ns_ms(union_duration(by_type["broadcast"])),
                    "comm_reduce_scatter_ms": ns_ms(union_duration(by_type["reduce_scatter"])),
                    "comm_allreduce_ms": ns_ms(union_duration(by_type["allreduce"])),
                    "comm_other_ms": ns_ms(union_duration(by_type["other"])),
                    "comm_uncovered_compute_ms": ns_ms(union_difference_duration(comm, compute)),
                })
                # Synchronization at the end of every forward makes its device
                # completion part of the request latency. Without any forward
                # kernels this is not a valid GPU timing result.
                if not compute:
                    raise ValueError(f"rank {rank}, request {step}: no GPU forward kernels")
            rows.append(row)
    return rows


_RANK_CONTEXT = None


def _request_rank_worker(rank):
    if _RANK_CONTEXT is None:
        raise RuntimeError("Rank workers must inherit the read-only CPU trace")
    output_dir, trace = _RANK_CONTEXT
    with acyclic_interval_work():
        return rank, compute_request_rows(output_dir, trace, ranks=[rank])


def compute_request_rows_parallel(output_dir, trace, workers=4, diagnostics=None):
    """Bounded Linux fork workers; send only rank IDs, never pickle full traces.

    Workers touch their own rank's events. COW/reference-count overhead still
    exists; cap concurrency and reserve memory rather than promising zero copy.
    GPU/CPU matrix scheduling remains synchronous and unchanged.
    """
    if workers < 1 or workers > 8:
        raise ValueError("parser workers must be between 1 and 8")
    ranks = sorted(trace["rank_pid"]) if trace else []
    expected = int(json.loads((Path(output_dir) / "run.json").read_text())["world_size"])
    if trace and ranks != list(range(expected)):
        raise ValueError("Missing/unexpected inference rank coverage")
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    count = min(workers, len(ranks), cpus)
    if diagnostics is not None:
        diagnostics.update(requested_rank_workers=workers, actual_rank_workers=1,
                           multiprocessing_backend='sequential')
    # Non-Linux/spawn would serialize the complete trace for every child.
    if sys.platform != "linux" or count < 2:
        print("[parser] request accounting: sequential", flush=True)
        with acyclic_interval_work():
            return compute_request_rows(output_dir, trace)
    # Conservative COW budget: parent RSS per concurrent child plus 4 GiB.
    # Falling back changes performance only, never accounting or rank coverage.
    available = available_memory_bytes()
    rss = int(Path('/proc/self/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
    count = max(1, min(count, max(0, available - 4 * 1024**3) // max(1, rss)))
    if count == 1:
        print("[parser] request accounting: sequential (memory budget)", flush=True)
        with acyclic_interval_work():
            return compute_request_rows(output_dir, trace)
    global _RANK_CONTEXT
    if _RANK_CONTEXT is not None:
        raise RuntimeError("Nested inference parser pools are not supported")
    _RANK_CONTEXT = (output_dir, trace)
    # Freeze parent before fork, preventing GC traversal from dirtying every
    # unrelated rank's pages. Preserve pre-existing frozen objects if any.
    owned_freeze = gc.get_freeze_count() == 0
    if owned_freeze:
        gc.freeze()
    print(f"[parser] request accounting: {count} rank workers", flush=True)
    if diagnostics is not None:
        diagnostics.update(actual_rank_workers=count, multiprocessing_backend='fork_rank_only',
                           available_memory_bytes=available, parent_rss_before_pool=rss)
    rows = []
    try:
        with multiprocessing.get_context("fork").Pool(count) as pool:
            for rank, result in pool.imap_unordered(_request_rank_worker, ranks):
                rows.extend(result)
                print(f"[parser] rank {rank}: {len(result)} requests complete", flush=True)
    finally:
        _RANK_CONTEXT = None
        if owned_freeze:
            gc.unfreeze()
    rows.sort(key=lambda row: (row['rank'], row['request']))
    return rows


def aggregate(rows: list[dict], world: int) -> dict:
    by_step = defaultdict(list)
    for row in rows:
        by_step[row["request"]].append(row)
    if any(len(group) != world for group in by_step.values()):
        raise ValueError("Not all inference replicas completed every request")
    result = {"slowest_replica_per_request": {}, "mean_replica_per_request": {},
              "all_replica_requests": {}}
    for key, _ in METRICS:
        present = [row[key] for row in rows if row[key] is not None]
        if len(present) not in (0, len(rows)):
            raise ValueError(f"Partial metric coverage: {key}")
        for mode in result:
            if not present:
                result[mode][key] = {"p50": None, "p95": None}
                continue
            if mode == "slowest_replica_per_request":
                values = [max(row[key] for row in group) for _, group in sorted(by_step.items())]
            elif mode == "mean_replica_per_request":
                values = [sum(row[key] for row in group) / world for _, group in sorted(by_step.items())]
            else:
                values = present
            result[mode][key] = {
                "p50": round(trace_tools.percentile(values, .50), 3),
                "p95": round(trace_tools.percentile(values, .95), 3),
            }
    return result


def make_timeline(output_dir: Path, trace: dict, rows: list[dict], max_requests: int = 10) -> None:
    rank = 0
    step_ids = sorted({row["request"] for row in rows if row["rank"] == rank})[:max_requests]
    if not step_ids:
        raise ValueError("No measured rank-0 requests for the timeline")
    events = index_nvtx(trace)
    first = events[(rank, step_ids[0])]["cpu_step"]["start"]
    last = events[(rank, step_ids[-1])]["cpu_step"]["end"]
    if last <= first:
        raise ValueError("Invalid timeline duration")
    duration_ns = last - first
    host_by_step_phase = {(item["step"], item["phase"]): item
                          for item in trace_tools.read_jsonl(output_dir / "main_r0.jsonl")}
    gpu_events = [item for item in trace["gpu_events"].get(rank, [])
                  if item["end"] > first and item["start"] < last]
    selected_steps = set(step_ids)
    forward = trace_tools.clipped(
        [(item["start"], item["end"]) for item in gpu_events
         if item["step"] in selected_steps and item["type"] == "kernel"
         and item["phase"] == "cpu_forward" and item["category"] != "comm"], first, last)
    h2d = trace_tools.clipped(
        [(item["start"], item["end"]) for item in gpu_events
         if item["step"] in selected_steps and item["category"] == "h2d"], first, last)
    h2d_overlap = trace_tools.duration(trace_tools.intersection(h2d, forward))
    separate_h2d = h2d_overlap > 0
    main_lane = "CPU 主线程阶段墙钟"
    gpu_lane = "GPU 计算"
    comm_lane = "通信 NCCL"
    idle_lane = "无已记录 CUDA 活动"
    worker_events = {}
    for path in sorted(output_dir.glob("worker_r0_w*.jsonl")):
        records = trace_tools.read_jsonl(path)
        if records:
            worker_events[records[0]["worker"]] = records
    lanes = [main_lane, *[f"CPU worker {w}" for w in sorted(worker_events)],
             gpu_lane, comm_lane, idle_lane]
    left, span, width, row_height, chart_top = 220, 1400, 1660, 31, 132
    height = 162 + row_height * len(lanes)
    grid_top = chart_top - 5
    y_by_lane = {name: chart_top + index * row_height for index, name in enumerate(lanes)}
    colors = trace_tools.COLORS
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="20" y="28" font-size="20" font-family="sans-serif" fill="#111827">'
        f'推理时间轴 · rank 0 · {html.escape(str(json.loads((output_dir / "run.json").read_text()).get("model", "model")).upper())}</text>',
        '<text x="20" y="49" font-size="12" font-family="sans-serif" fill="#6b7280">'
        f'预热后请求 {step_ids[0]}–{step_ids[-1]}（{len(step_ids)} 次）；'
        f'拷贝不展示，统计口径不变；全部请求数值见 CSV/summary。</text>',
        '<rect x="14" y="57" width="1632" height="62" rx="7" fill="#f8fafc"/>',
    ]
    legends = [
        (79, "主线程 / GPU 阶段", [
            ("cpu_batch_next", "输入", 190),
            ("forward", "前向", 430), ("optimizer", "输出", 550),
            ("idle", "无 CUDA 活动", 670),
            ("worker_data_processing", "DataLoader 数据处理", 900),
        ]),
        (105, "NCCL", [
            ("comm_all_gather", "AllGather", 190),
            ("comm_reduce_scatter", "ReduceScatter", 430),
            ("comm_all_reduce", "AllReduce", 610),
            ("comm_other", "Broadcast/Other", 770),
        ]),
    ]
    for y, heading, entries in legends:
        parts.append(f'<text x="25" y="{y}" font-size="12" font-family="sans-serif" '
                     f'font-weight="bold" fill="#334155">{html.escape(heading)}</text>')
        for key, label, x in entries:
            parts.append(f'<rect x="{x}" y="{y-11}" width="12" height="12" rx="2" fill="{colors[key]}"/>')
            parts.append(f'<text x="{x+18}" y="{y}" font-size="12" font-family="sans-serif" '
                         f'fill="#334155">{html.escape(label)}</text>')
    for lane in lanes:
        y = y_by_lane[lane]
        parts.append(f'<text x="20" y="{y+19}" font-size="13" font-family="sans-serif" '
                     f'fill="#374151">{html.escape(lane)}</text>')
        parts.append(f'<line x1="{left}" y1="{y+27}" x2="{left+span}" y2="{y+27}" stroke="#e5e7eb"/>')
    for fraction in (0, .25, .5, .75, 1):
        x = left + span * fraction
        parts.append(f'<line x1="{x:.1f}" y1="{grid_top}" x2="{x:.1f}" y2="{height-19}" stroke="#f3f4f6"/>')
        parts.append(f'<text x="{x:.1f}" y="{height-7}" text-anchor="middle" font-size="11" '
                     f'font-family="sans-serif" fill="#6b7280">{duration_ns / 1_000_000 * fraction:.0f} ms</text>')

    def bar(begin: int, finish: int, lane: str, color: str, tip: str,
            subpixel_tick: bool = True) -> None:
        start, end = max(first, begin), min(last, finish)
        if end <= start:
            return
        x = left + span * (start - first) / duration_ns
        actual_width = span * (end - start) / duration_ns
        w = max(1, actual_width) if subpixel_tick else actual_width
        if w < .05:
            return
        geometry = (f"{x:.1f}", str(y_by_lane[lane]+5), f"{w:.1f}", "18", "3")
        if not rectangles.keep(lane, color, geometry):
            return
        parts.append(f'<rect x="{x:.1f}" y="{y_by_lane[lane]+5}" width="{w:.1f}" height="18" '
                     f'rx="3" fill="{color}"><title>{html.escape(tip)}</title></rect>')

    rectangles = RectDeduplicator()
    # Input, forward and output occupy one CPU main-thread lane, just as
    # training phases share the CPU-main lane in the reference plot.
    for step in step_ids:
        phases = events[(rank, step)]
        for phase, color in (("cpu_input", colors["cpu_batch_next"]),
                             ("cpu_forward", colors["forward"]),
                             ("cpu_output", colors["optimizer"])):
            if phase in phases:
                item = phases[phase]
                begin, finish = item["start"], item["end"]
            else:
                record = host_by_step_phase.get((step, phase))
                if record is None:
                    raise ValueError(f"rank {rank}, request {step}: missing {phase} host boundary")
                marker = phases["cpu_forward"]
                forward_host = host_by_step_phase[(step, "cpu_forward")]
                offset = marker["start"] - forward_host["start_ns"]
                begin, finish = record["start_ns"] + offset, record["end_ns"] + offset
            bar(begin, finish, main_lane, color, f"request {step} {phase} {(finish-begin)/1_000_000:.3f} ms")

    offset = first - host_by_step_phase[(step_ids[0], "cpu_step")]["start_ns"]
    for worker, records in worker_events.items():
        intervals = [(r["start_ns"] + offset, r["end_ns"] + offset) for r in records
                     if r["phase"] in {"worker_fetch", "worker_collate"}]
        for begin, finish in trace_tools.merged(intervals):
            bar(begin, finish, f"CPU worker {worker}", colors["worker_data_processing"],
                "DataLoader 取样+组批墙钟（数值表另计线程实际CPU运行）")

    # Union same-color device intervals before rendering: the visible coverage
    # is unchanged while the SVG does not grow with every individual kernel.
    # Copies remain in busy/idle accounting and numerical metrics, but are hidden.
    for begin, finish in forward:
        bar(begin, finish, gpu_lane, colors["forward"],
            f"GPU 前向 {(finish-begin)/1_000_000:.3f} ms")
    for collective, color_key in (("allgather", "comm_all_gather"),
                                  ("reducescatter", "comm_reduce_scatter"),
                                  ("allreduce", "comm_all_reduce"),
                                  ("other", "comm_other")):
        ranges = trace_tools.clipped(
            [(item["start"], item["end"]) for item in gpu_events
             if item["step"] in selected_steps and item["category"] == "comm"
             and (collective_type(item).replace("_", "") == collective
                  if collective != "other" else collective_type(item) in {"other", "broadcast"})],
            first, last)
        for begin, finish in ranges:
            bar(begin, finish, comm_lane, colors[color_key],
                f"NCCL {collective} {(finish-begin)/1_000_000:.3f} ms")
    busy = trace_tools.merged([(item["start"], item["end"]) for item in gpu_events])
    for begin, finish in trace_tools.difference([(first, last)], busy):
        bar(begin, finish, idle_lane, colors["idle"],
            f"无已记录 CUDA 活动 {(finish-begin)/1_000_000:.3f} ms", subpixel_tick=False)

    # Draw request boundaries last so they stay visible above long CPU bars.
    for step in step_ids:
        boundary = events[(rank, step)]["cpu_step"]["start"]
        x = left + span * (boundary - first) / duration_ns
        parts.append(f'<line x1="{x:.1f}" y1="{grid_top}" x2="{x:.1f}" y2="{height-19}" '
                     'stroke="#94a3b8" stroke-dasharray="4 4"/>')
        parts.append(f'<text x="{x+4:.1f}" y="{grid_top-4}" font-size="11" font-family="sans-serif" '
                     f'fill="#475569">request {step}</text>')
    parts.append('</svg>')
    (output_dir / "timeline_rank0.svg").write_text("\n".join(parts), encoding="utf-8")
    (output_dir / "timeline_rank0_render.json").write_text(json.dumps(rectangles.report(), indent=2))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sqlite", type=Path, help="Nsight SQLite export; required for device/NCCL metrics")
    parser.add_argument("--parser-workers", type=int,
                        default=int(os.environ.get("PROFILER_PARSER_WORKERS", "4")))
    args = parser.parse_args()
    output_dir = args.output_dir
    run = json.loads((output_dir / "run.json").read_text(encoding="utf-8"))
    if not 1 <= args.parser_workers <= 8:
        parser.error("--parser-workers must be between 1 and 8")
    recorder = PhaseRecorder(output_dir)
    trace = recorder.call("load_trace", trace_tools.load_trace, args.sqlite) if args.sqlite else None
    if trace:
        recorder.data['counts'] = {'ranks': len(trace['rank_pid']),
            'gpu_events': sum(map(len, trace['gpu_events'].values())),
            'sync_events': sum(map(len, trace['sync_events'].values()))}
    offsets={}
    if trace is not None:
        offsets=recorder.call("clock_alignment", trace_tools.host_clock_alignment, trace, output_dir)
    rows = recorder.call("request_accounting", compute_request_rows_parallel,
                         output_dir, trace, args.parser_workers, diagnostics=recorder.data['counts'])
    metrics = recorder.call("aggregate", aggregate, rows, int(run["world_size"]))
    data_metrics = recorder.call("worker_statistics", summarize_data, output_dir, run, trace_tools)
    fields = ["rank", "request", *(key for key, _ in METRICS)]
    write_csv(output_dir / "per_request.csv", rows, fields)
    report = {"metadata": run, "metric_units": "milliseconds per complete inference request",
              "device_metrics_available": trace is not None,
              "metrics": metrics,
              "data_processing": data_metrics,
              "definitions": {
                  "total_ms": "CPU request entry to fully materialized output, including CUDA completion",
                  "gpu_forward_ms": "union of non-NCCL CUDA kernels launched by forward; no backward/optimizer",
                  "cpu_input_ms": "main-thread input/transfer CPU only; NOT DataLoader worker CPU. See data_processing",
                  "cpu_output_ms": "main-thread active CPU time in output postprocessing",
                  "queue_wait_ms": "zero by construction: closed-loop client has no request queue",
                  "comm_gpu_ms": "union of all NCCL CUDA kernel intervals",
                  "comm_uncovered_compute_ms": "NCCL intervals not overlapped by forward compute",
              }}
    (output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    recorder.call("extended_metrics", process_node_metrics,
                  output_dir,trace,offsets,run,sqlite_path=args.sqlite,inference=True)
    table = [TABLE_HEADERS]
    mean_table = [TABLE_HEADERS]
    device = json.loads((output_dir / "device_r0.json").read_text(encoding="utf-8"))
    for mode, label, target in (("slowest_replica_per_request", "最慢device", table),
                                ("mean_replica_per_request", "平均device", mean_table)):
        for percentile in ("p50", "p95"):
            target.append([device["gpu_name"] + " / " + run["model"], run["world_size"],
                           run["batch_size_per_replica"], f"{label} {percentile.upper()}",
                           *[metrics[mode][key][percentile] for key, _ in METRICS],
                           "timeline_rank0.svg" if trace is not None else ""])
    with (output_dir / "table.csv").open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows(table)
    with (output_dir / "table_mean.csv").open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows(mean_table)
    (output_dir / "table_layout.json").write_text(json.dumps({
        "headers": TABLE_HEADERS, "groups": TABLE_GROUPS,
        "rows_per_experiment": 2, "row_height_px": 27,
        "timeline_column": "T", "timeline_merge_rows": 2,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "statistics_ready.json").write_text(json.dumps({
        "rank_request_rows": len(rows), "validated": False,
        "note": "Numerical outputs saved; not an acceptance/completion marker"}))
    print("[parser] Numerical outputs saved before plotting; not yet validated", flush=True)
    if trace is not None:
        recorder.call("timeline", make_timeline, output_dir, trace, rows)
    recorder.complete()
    print(f"Wrote {len(rows)} measured rank-requests and two-row max/mean tables to {output_dir}")


if __name__ == "__main__":
    main()

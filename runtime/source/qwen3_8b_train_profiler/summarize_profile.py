"""Summarize a short Nsight Systems Qwen3 training trace.

Inputs: the Nsight-exported SQLite file and profile_train.py's JSONL files.
Outputs: per_step.csv, worker_summary.csv, summary.md, and one SVG timeline
per rank. All interval totals use unions, not sums of overlapping kernels.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
import csv
import html
import json
import math
import multiprocessing
import sqlite3
import statistics
import time
from collections import defaultdict
from pathlib import Path


NS_PER_MS = 1_000_000
PID_MASK = ~((1 << 24) - 1)
PHASES = {"cpu_batch_next", "cpu_h2d", "cpu_forward", "cpu_backward", "cpu_optimizer"}
ATTRIBUTION_PHASES = PHASES | {"cpu_diagnostics"}
COLORS = {
    "cpu_batch_next": "#f59e0b",
    "cpu_h2d": "#0891b2",
    "cpu_forward": "#2563eb",
    "cpu_backward": "#7c3aed",
    "cpu_optimizer": "#16a34a",
    "worker_data_processing": "#0d9488",
    "h2d": "#0891b2",
    "forward": "#2563eb",
    "backward": "#7c3aed",
    "optimizer": "#16a34a",
    "comm_all_gather": "#dc2626",
    "comm_reduce_scatter": "#ea580c",
    "comm_all_reduce": "#db2777",
    "comm_other": "#64748b",
    "idle": "#cbd5e1",
    "other": "#94a3b8",
}


def merged(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    result: list[list[int]] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if not result or start > result[-1][1]:
            result.append([start, end])
        else:
            result[-1][1] = max(end, result[-1][1])
    return [(a, b) for a, b in result]


def clipped(intervals: list[tuple[int, int]], start: int, end: int) -> list[tuple[int, int]]:
    return merged([(max(a, start), min(b, end)) for a, b in intervals if a < end and b > start])


def duration(intervals: list[tuple[int, int]]) -> int:
    return sum(end - start for start, end in merged(intervals))


def intersection(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> list[tuple[int, int]]:
    left, right = merged(a), merged(b)
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        begin = max(left[i][0], right[j][0])
        end = min(left[i][1], right[j][1])
        if begin < end:
            result.append((begin, end))
        if left[i][1] < right[j][1]:
            i += 1
        else:
            j += 1
    return result


def difference(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> list[tuple[int, int]]:
    result = []
    subtractors = merged(b)
    block_index = 0
    for start, end in merged(a):
        cursor = start
        while block_index < len(subtractors) and subtractors[block_index][1] <= start:
            block_index += 1
        next_block = block_index
        while next_block < len(subtractors) and subtractors[next_block][0] < end:
            block_start, block_end = subtractors[next_block]
            if block_start > cursor:
                result.append((cursor, min(block_start, end)))
            cursor = max(cursor, block_end)
            if cursor >= end:
                break
            next_block += 1
        if cursor < end:
            result.append((cursor, end))
        block_index = next_block
    return result


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return math.nan
    values = sorted(values)
    position = (len(values) - 1) * fraction
    low = math.floor(position)
    high = math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def label_parts(text: str) -> dict | None:
    if not text.startswith("qprof|"):
        return None
    parts = text.split("|")
    if len(parts) != 4 or not parts[1].startswith("r"):
        return None
    try:
        rank = int(parts[1][1:])
        if parts[2].startswith("s"):
            return {"rank": rank, "step": int(parts[2][1:]), "phase": parts[3]}
        if parts[2].startswith("w"):
            return {"rank": rank, "worker": int(parts[2][1:]), "phase": parts[3]}
    except ValueError:
        return None
    return None


def load_trace(path: Path) -> dict:
    database = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    host_phase_table = ('HOST_PHASE_EVENTS' if database.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='HOST_PHASE_EVENTS'"
    ).fetchone() else 'NVTX_EVENTS')
    strings = dict(database.execute("SELECT id,value FROM StringIds"))
    nvtx_by_thread: dict[int, list[dict]] = defaultdict(list)
    rank_pid = {}
    worker_nvtx: dict[tuple[int, int], list[dict]] = defaultdict(list)
    rank_phases: dict[int, list[dict]] = defaultdict(list)
    main_tids: dict[int, int] = {}
    for start, end, text, global_tid in database.execute(
        f"SELECT start,end,text,globalTid FROM {host_phase_table} WHERE text LIKE 'qprof|%' AND end IS NOT NULL"
    ):
        parsed = label_parts(text)
        if parsed is None or global_tid is None:
            continue
        item = {"start": start, "end": end, "tid": global_tid, **parsed}
        nvtx_by_thread[global_tid].append(item)
        if "step" in parsed:
            rank_pid[parsed["rank"]] = global_tid & PID_MASK
            if parsed["phase"] == "cpu_step":
                main_tids[parsed["rank"]] = global_tid
            if parsed["phase"] in ATTRIBUTION_PHASES:
                rank_phases[parsed["rank"]].append(item)
        elif "worker" in parsed:
            worker_nvtx[(parsed["rank"], parsed["worker"])].append(item)

    if not rank_pid:
        raise ValueError("No qprof NVTX ranges in the SQLite trace")
    pid_rank = {pid: rank for rank, pid in rank_pid.items()}
    for ranges in nvtx_by_thread.values():
        ranges.sort(key=lambda event: event["start"])

    thread_phase_index = {}
    for tid, ranges in nvtx_by_thread.items():
        phase_ranges = [item for item in ranges if item["phase"] in ATTRIBUTION_PHASES]
        thread_phase_index[tid] = (
            phase_ranges,
            [item["start"] for item in phase_ranges],
        )
    rank_phase_index = {}
    for rank, ranges in rank_phases.items():
        phase_ranges = sorted(ranges, key=lambda event: event["start"])
        rank_phase_index[rank] = (
            phase_ranges,
            [item["start"] for item in phase_ranges],
        )

    launches = {}
    sync_events: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for start, end, global_tid, correlation_id, name_id in database.execute(
        "SELECT start,end,globalTid,correlationId,nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME "
        "WHERE globalTid IS NOT NULL"
    ):
        pid = global_tid & PID_MASK
        if pid not in pid_rank:
            continue
        rank = pid_rank[pid]
        name = strings.get(name_id, "")
        if global_tid == main_tids.get(rank) and "Synchronize" in name:
            sync_events[rank].append((start, end))
        if correlation_id is None:
            continue
        key = (pid, correlation_id)
        # A correlation ID is unique within one process; choose its earliest API.
        if key not in launches or start < launches[key][0]:
            launches[key] = (start, global_tid)

    def enclosing_phase(index: tuple[list[dict], list[int]] | None,
                        timestamp: int) -> dict | None:
        if index is None:
            return None
        ranges, starts = index
        position = bisect_right(starts, timestamp) - 1
        if position < 0:
            return None
        item = ranges[position]
        return item if timestamp <= item["end"] else None

    def assigned(pid: int, correlation_id: int | None) -> tuple[int | None, str | None]:
        launch = launches.get((pid, correlation_id))
        if launch is None:
            return None, None
        launch_time, tid = launch
        item = enclosing_phase(thread_phase_index.get(tid), launch_time)
        if item is None:
            # Autograd launches many backward kernels from engine threads,
            # while our NVTX range is on the main Python thread. Use the
            # process's enclosing phase, not the launch thread alone.
            item = enclosing_phase(rank_phase_index.get(pid_rank[pid]), launch_time)
        if item is None:
            return None, None
        return item["step"], item["phase"]

    gpu_events: dict[int, list[dict]] = defaultdict(list)
    unassigned_count = defaultdict(int)
    if database.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='CUPTI_ACTIVITY_KIND_KERNEL'"
    ).fetchone():
        rows = database.execute(
            "SELECT start,end,globalPid,correlationId,shortName,deviceId FROM CUPTI_ACTIVITY_KIND_KERNEL"
        )
        for start, end, pid, correlation, name_id, device_id in rows:
            if pid not in pid_rank:
                continue
            step, phase = assigned(pid, correlation)
            name = strings.get(name_id, "")
            is_comm = "nccl" in name.lower()
            collective = (
                "all_gather" if "allgather" in name.lower()
                else "reduce_scatter" if "reducescatter" in name.lower()
                else "all_reduce" if "allreduce" in name.lower()
                else "other"
            ) if is_comm else None
            category = "comm" if is_comm else {
                "cpu_forward": "forward",
                "cpu_backward": "backward",
                "cpu_optimizer": "optimizer",
            }.get(phase, "other")
            if step is None:
                unassigned_count[pid_rank[pid]] += 1
            gpu_events[pid_rank[pid]].append(
                {
                    "start": start,
                    "end": end,
                    "step": step,
                    "category": category,
                    "phase": phase,
                    "name": name,
                    "type": "kernel",
                    "collective": collective,
                    "device_id": device_id,
                }
            )
    if database.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='CUPTI_ACTIVITY_KIND_MEMCPY'"
    ).fetchone():
        for start, end, pid, correlation, kind, device_id in database.execute(
            "SELECT start,end,globalPid,correlationId,copyKind,deviceId FROM CUPTI_ACTIVITY_KIND_MEMCPY"
        ):
            if pid not in pid_rank:
                continue
            step, phase = assigned(pid, correlation)
            category = "h2d" if kind == 1 else "other"
            if step is None:
                unassigned_count[pid_rank[pid]] += 1
            gpu_events[pid_rank[pid]].append(
                {
                    "start": start,
                    "end": end,
                    "step": step,
                    "category": category,
                    "phase": phase,
                    "name": str(kind),
                    "type": "memcpy",
                    "device_id": device_id,
                }
            )
    database.close()
    return {
        "host_phase_source": 'buffered_monotonic_host_spans' if host_phase_table == 'HOST_PHASE_EVENTS' else 'NVTX',
        "gpu_events": gpu_events,
        "worker_nvtx": worker_nvtx,
        "rank_pid": rank_pid,
        "unassigned_count": unassigned_count,
        "nvtx_by_thread": nvtx_by_thread,
        "sync_events": sync_events,
    }


def to_ms(nanoseconds: int | float) -> float:
    return round(nanoseconds / NS_PER_MS, 3)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def communication_metrics(events: list[dict], start: int, end: int) -> dict:
    """Per-kind unions may overlap; count overlap without double-counting total."""
    from profiler_metrics_20261012.postprocess import union_duration
    keys = ("comm_forward_allgather_ms", "comm_backward_allgather_ms",
            "comm_gradient_reduce_scatter_ms", "comm_allreduce_ms",
            "comm_other_collectives_ms")
    groups = {key: [] for key in keys}
    for item in events:
        if item["category"] != "comm":
            continue
        kind, phase = item.get("collective"), item.get("phase")
        if kind == "all_gather" and phase in ("cpu_forward", "cpu_backward"):
            key = keys[0 if phase == "cpu_forward" else 1]
        elif kind == "reduce_scatter" and phase == "cpu_backward":
            key = keys[2]
        elif kind == "all_reduce":
            key = keys[3]
        else:
            key = keys[4]
        groups[key].append((item["start"], item["end"]))
    groups = {key: clipped(value, start, end) for key, value in groups.items()}
    all_intervals = [interval for value in groups.values() for interval in value]
    union_ns = duration(all_intervals)
    # Sweep already-unioned categories, so concurrency means different kinds,
    # not overlapping kernels of the same kind.
    boundaries = defaultdict(int)
    for a, b in all_intervals:
        boundaries[a] += 1
        boundaries[b] -= 1
    count = overlap_ns = excess_ns = 0
    previous = start
    for timestamp, delta in sorted(boundaries.items()):
        width = timestamp - previous
        if count > 1:
            overlap_ns += width
            excess_ns += (count - 1) * width
        count += delta
        previous = timestamp
    result = {key: to_ms(union_duration(value)) for key, value in groups.items()}
    result["comm_allgather_ms"] = to_ms(duration(groups[keys[0]] + groups[keys[1]]))
    result["comm_classified_union_ms"] = to_ms(union_ns)
    result["comm_collective_overlap_ms"] = to_ms(overlap_ns)
    result["comm_collective_overlap_excess_ms"] = to_ms(excess_ns)
    assert sum(union_duration(value) for value in groups.values()) - excess_ns == union_ns
    return result


def host_clock_alignment(trace: dict, output_dir: Path) -> dict[int, int]:
    offsets = {}
    anchors_by_rank: dict[int, list[dict]] = defaultdict(list)
    for ranges in trace["nvtx_by_thread"].values():
        for event in ranges:
            if "step" in event and event["phase"] in PHASES:
                anchors_by_rank[event["rank"]].append(event)
    for rank in trace["rank_pid"]:
        host = {
            (event["step"], event["phase"]): event
            for event in read_jsonl(output_dir / f"main_r{rank}.jsonl")
        }
        deltas = []
        for event in anchors_by_rank.get(rank, []):
            matching = host.get((event["step"], event["phase"]))
            if matching:
                deltas.extend([
                    event["start"] - matching["start_ns"],
                    event["end"] - matching["end_ns"],
                ])
        if len(deltas) < 4:
            raise ValueError(f"rank {rank}: insufficient NVTX/host clock anchors")
        offset = int(statistics.median(deltas))
        max_residual_ms = max(abs(value - offset) for value in deltas) / NS_PER_MS
        if max_residual_ms > 20:
            raise ValueError(f"rank {rank}: NVTX/host clock disagreement {max_residual_ms:.3f} ms")
        offsets[rank] = offset
        print(f"rank={rank} clock_alignment_max_residual_ms={max_residual_ms:.3f}")
    return offsets


def summarize_workers(output_dir: Path, trace: dict, offsets: dict[int, int],
                      warmup: int, steps: int) -> list[dict]:
    rows = []
    windows = {}
    step_events_by_rank: dict[int, list[dict]] = defaultdict(list)
    for ranges in trace["nvtx_by_thread"].values():
        for item in ranges:
            if (item.get("phase") == "cpu_step"
                    and warmup <= item.get("step", -1) < steps):
                step_events_by_rank[item["rank"]].append(item)
    for rank in trace["rank_pid"]:
        step_events = step_events_by_rank.get(rank, [])
        if not step_events:
            raise ValueError(f"No measured CPU step window for rank {rank}")
        windows[rank] = min(item["start"] for item in step_events), max(
            item["end"] for item in step_events
        )
    for path in sorted(output_dir.glob("worker_r*_w*.jsonl")):
        raw = read_jsonl(path)
        if not raw:
            continue
        rank = raw[0]["rank"]
        window_start, window_end = windows[rank]
        events = []
        for item in raw:
            start, end = item["start_ns"] + offsets[rank], item["end_ns"] + offsets[rank]
            clipped_start, clipped_end = max(start, window_start), min(end, window_end)
            if clipped_start >= clipped_end:
                continue
            events.append({
                **item,
                "start_ns": clipped_start,
                "end_ns": clipped_end,
                "thread_cpu_ns": round(item["thread_cpu_ns"] *
                                       (clipped_end - clipped_start) / (end - start)),
            })
        events.sort(key=lambda item: item["start_ns"])
        fetch = [item for item in events if item["phase"] == "worker_fetch"]
        collate = [item for item in events if item["phase"] == "worker_collate"]
        busy_wall = sum(item["end_ns"] - item["start_ns"] for item in events)
        busy_cpu = sum(item["thread_cpu_ns"] for item in events)
        busy_union = duration(merged([(item["start_ns"], item["end_ns"]) for item in events]))
        # Time between collate completion and the next fetch may mean waiting
        # for work OR a full output queue; the DataLoader does not expose which.
        between_items = []
        for previous, following in zip(collate, fetch[1:]):
            if following["start_ns"] > previous["end_ns"]:
                between_items.append(following["start_ns"] - previous["end_ns"])
        rows.append(
            {
                "rank": rank,
                "worker": raw[0]["worker"],
                "fetch_count": len(fetch),
                "fetch_wall_ms": to_ms(sum(x["end_ns"] - x["start_ns"] for x in fetch)),
                "collate_wall_ms": to_ms(sum(x["end_ns"] - x["start_ns"] for x in collate)),
                "data_processing_wall_ms": to_ms(busy_union),
                "worker_cpu_run_ms": to_ms(busy_cpu),
                "inside_work_non_cpu_ms": to_ms(max(0, busy_wall - busy_cpu)),
                "between_items_gap_ms": to_ms(sum(between_items)),
                "no_observed_work_ms": to_ms(window_end - window_start - busy_union),
                "observation_span_ms": to_ms(window_end - window_start),
                "wait_cause": "No observed work includes task/queue wait and idle; not exact OS blocked time",
            }
        )
    write_csv(output_dir / "worker_summary.csv", rows)
    return rows


def compute_rows(trace: dict, output_dir: Path, warmup: int, steps: int,
                 batch_size: int, seq_len: int, ranks: list[int] | None = None,
                 write_output: bool = True) -> list[dict]:
    from profiler_metrics_20261012.postprocess import union_duration, union_difference_duration, captured_start_boundary
    capture_metadata = json.loads((output_dir / 'run.json').read_text()) if (output_dir / 'run.json').is_file() else {}
    rows = []
    nvtx_by_rank_step: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for ranges in trace["nvtx_by_thread"].values():
        for item in ranges:
            if "step" in item:
                nvtx_by_rank_step[(item["rank"], item["step"])].append(item)
    for rank in (sorted(trace["rank_pid"]) if ranks is None else ranks):
        events = sorted(trace["gpu_events"].get(rank, []), key=lambda item: item["start"])
        phase_records = read_jsonl(output_dir / f"main_r{rank}.jsonl")
        by_step_phase = {(item["step"], item["phase"]): item for item in phase_records}
        sync_events = sorted(trace["sync_events"].get(rank, []))
        sync_by_step = {}
        active_sync = []
        sync_cursor = 0
        for step in range(warmup, steps):
            cpu_step_ranges = [
                (item["start"], item["end"])
                for item in nvtx_by_rank_step.get((rank, step), [])
                if item["phase"] == "cpu_step"
            ]
            if not cpu_step_ranges:
                sync_by_step[step] = 0
                continue
            cpu_start = min(start for start, _ in cpu_step_ranges)
            cpu_end = max(end for _, end in cpu_step_ranges)
            active_sync = [item for item in active_sync if item[1] > cpu_start]
            while sync_cursor < len(sync_events) and sync_events[sync_cursor][0] < cpu_end:
                item = sync_events[sync_cursor]
                if item[1] > cpu_start:
                    active_sync.append(item)
                sync_cursor += 1
            sync_by_step[step] = duration(intersection(active_sync, cpu_step_ranges))
        optimizer_ends = {}
        for item in events:
            if item["step"] is not None and item["category"] == "optimizer":
                optimizer_ends[item["step"]] = max(
                    optimizer_ends.get(item["step"], 0), item["end"]
                )
        step_windows = {}
        initial_boundary = captured_start_boundary(trace, rank, warmup, capture_metadata)
        for step in range(warmup, steps):
            start = initial_boundary if step == warmup and initial_boundary is not None else optimizer_ends.get(step - 1)
            end = optimizer_ends.get(step)
            if start is None or end is None or end <= start:
                raise ValueError(f"rank {rank} step {step}: missing GPU optimizer completion timestamps")
            step_windows[step] = (start, end)

        # Assign events to monotonic step windows with one sweep. Keeping the
        # active set preserves rare kernels/copies that cross a window boundary
        # without rescanning the complete trace for every step.
        window_events_by_step = {}
        active_events = []
        event_cursor = 0
        for step, (start, end) in step_windows.items():
            active_events = [item for item in active_events if item["end"] > start]
            while event_cursor < len(events) and events[event_cursor]["start"] < end:
                item = events[event_cursor]
                if item["end"] > start:
                    active_events.append(item)
                event_cursor += 1
            window_events_by_step[step] = list(active_events)

        for step, (start, end) in step_windows.items():
            window_events = window_events_by_step[step]
            window = [(start, end)]
            by_category = {
                category: clipped(
                    [(item["start"], item["end"]) for item in window_events
                     if item["category"] == category],
                    start,
                    end,
                )
                for category in ["h2d", "forward", "backward", "optimizer", "comm", "other"]
            }
            compute = merged(by_category["forward"] + by_category["backward"] + by_category["optimizer"])
            all_busy = merged([interval for category in by_category.values() for interval in category])
            idle = difference(window, all_busy)
            comm_uncovered_ns = union_difference_duration(by_category["comm"], compute)
            comm_overlap_ns = union_duration(by_category["comm"]) - comm_uncovered_ns
            batch = by_step_phase.get((step, "cpu_batch_next"))
            nvtx_phases = [
                item for item in nvtx_by_rank_step.get((rank, step), [])
                if item["phase"] in PHASES
            ]
            data_wait_ranges = [(item["start"], item["end"]) for item in nvtx_phases
                                if item["phase"] == "cpu_batch_next"]
            submit_ranges = [(item["start"], item["end"]) for item in nvtx_phases
                             if item["phase"] != "cpu_batch_next"]
            idle_data = intersection(idle, data_wait_ranges)
            idle_submit = intersection(difference(idle, idle_data), submit_ranges)
            idle_unattributed = difference(idle, idle_data + idle_submit)
            comm_types = communication_metrics(window_events, start, end)
            main = {}
            for phase in PHASES:
                record = by_step_phase.get((step, phase))
                wall = record["end_ns"] - record["start_ns"] if record else 0
                cpu = record["thread_cpu_ns"] if record else 0
                main[f"{phase}_wall_ms"] = to_ms(wall)
                main[f"{phase}_thread_cpu_ms"] = to_ms(cpu)
            main_run_ns = sum(
                by_step_phase.get((step, phase), {}).get("thread_cpu_ns", 0)
                for phase in PHASES
            )
            main_blocked_inside_compute_ns = sum(
                max(0, record["end_ns"] - record["start_ns"] - record["thread_cpu_ns"])
                for phase in ["cpu_forward", "cpu_backward", "cpu_optimizer"]
                if (record := by_step_phase.get((step, phase))) is not None
            )
            rows.append(
                {
                    "rank": rank,
                    "step": step,
                    "step_gpu_wall_ms": to_ms(end - start),
                    "tokens_per_step_rank": batch_size * seq_len,
                    "gpu_h2d_ms": to_ms(union_duration(by_category["h2d"])),
                    "gpu_h2d_overlapped_compute_ms": to_ms(duration(intersection(by_category["h2d"], compute))),
                    "gpu_forward_ms": to_ms(union_duration(by_category["forward"])),
                    "gpu_backward_ms": to_ms(union_duration(by_category["backward"])),
                    "gpu_optimizer_ms": to_ms(union_duration(by_category["optimizer"])),
                    "comm_gpu_ms": to_ms(union_duration(by_category["comm"])),
                    **comm_types,
                    "comm_overlapped_compute_ms": to_ms(comm_overlap_ns),
                    "comm_uncovered_compute_ms": to_ms(comm_uncovered_ns),
                    "gpu_completely_idle_ms": to_ms(union_duration(idle)),
                    "gpu_idle_wait_data_ms": to_ms(union_duration(idle_data)),
                    "gpu_idle_wait_cpu_submit_ms": to_ms(union_duration(idle_submit)),
                    "gpu_idle_unattributed_ms": to_ms(union_duration(idle_unattributed)),
                    "gpu_other_ms": to_ms(union_duration(by_category["other"])),
                    "gpu_unassigned_event_count": sum(
                        1 for item in window_events if item["step"] is None
                    ),
                    "cpu_main_run_ms": to_ms(main_run_ns),
                    "cpu_cuda_sync_api_ms": to_ms(sync_by_step[step]),
                    "cpu_main_non_cpu_inside_compute_ms": to_ms(main_blocked_inside_compute_ns),
                    "cpu_batch_wait_proxy_ms": to_ms(
                        max(0, (batch["end_ns"] - batch["start_ns"] - batch["thread_cpu_ns"]))
                        if batch else 0
                    ),
                    **main,
                }
            )
    if write_output:
        write_csv(output_dir / "per_step.csv", rows)
    return rows


RANK_CONTEXT: tuple | None = None


def summarize_one_rank(rank: int) -> tuple[int, list[dict]]:
    if RANK_CONTEXT is None:
        raise RuntimeError("Rank workers must be forked after loading the trace")
    trace, output_dir, warmup, steps, batch_size, seq_len = RANK_CONTEXT
    return rank, compute_rows(trace, output_dir, warmup, steps, batch_size,
                              seq_len, ranks=[rank], write_output=False)


def make_svg(trace: dict, output_dir: Path, rank: int, warmup: int, steps: int,
             clock_offset: int, timeline_steps: int) -> None:
    from profiler_metrics_20261012.postprocess import RectDeduplicator, captured_start_boundary
    rectangles = RectDeduplicator()
    all_gpu_events = trace["gpu_events"].get(rank, [])
    timeline_end_step = min(steps - 1, warmup + timeline_steps - 1)
    optimizer_ends = {
        step: max(
            (event["end"] for event in all_gpu_events
             if event["step"] == step and event["category"] == "optimizer"),
            default=None,
        )
        for step in (warmup - 1, timeline_end_step)
    }
    metadata = json.loads((output_dir/'run.json').read_text()) if (output_dir/'run.json').is_file() else {}
    initial_boundary = captured_start_boundary(trace, rank, warmup, metadata)
    start = initial_boundary if initial_boundary is not None else optimizer_ends[warmup - 1]
    end = optimizer_ends[timeline_end_step]
    if start is None or end is None or end <= start:
        raise ValueError(f"rank {rank}: missing measured GPU optimizer boundaries")
    cpu_events = [
        event
        for ranges in trace["nvtx_by_thread"].values()
        for event in ranges
        if event["rank"] == rank and "step" in event
        and warmup <= event["step"] <= timeline_end_step
        and event["phase"] in PHASES and event["end"] > start and event["start"] < end
    ]
    gpu_events = [
        event for event in all_gpu_events
        if event["end"] > start and event["start"] < end
    ]
    if not cpu_events or not gpu_events:
        return
    worker_events = {}
    for path in sorted(output_dir.glob(f"worker_r{rank}_w*.jsonl")):
        raw = read_jsonl(path)
        if raw:
            worker_events[raw[0]["worker"]] = [
                {
                    "phase": item["phase"],
                    "start": item["start_ns"] + clock_offset,
                    "end": item["end_ns"] + clock_offset,
                }
                for item in raw
            ]
    span = end - start
    h2d_ranges = clipped(
        [(event["start"], event["end"]) for event in gpu_events if event["category"] == "h2d"],
        start, end,
    )
    compute_ranges = clipped(
        [(event["start"], event["end"]) for event in gpu_events
         if event["category"] in ("forward", "backward", "optimizer")],
        start, end,
    )
    h2d_compute_overlap = duration(intersection(h2d_ranges, compute_ranges))
    merge_h2d = h2d_compute_overlap == 0
    left, chart_width, row_height, width = 220, 1400, 31, 1660
    main_lane = "CPU 主线程阶段墙钟"
    lanes = [main_lane] + [f"CPU worker {i}" for i in sorted(worker_events)] + [
        "GPU 计算", "通信 NCCL", "无已记录 CUDA 活动"
    ]
    chart_top = 132
    grid_top = chart_top - 5
    height = 162 + row_height * len(lanes)
    y_by_lane = {lane: chart_top + index * row_height for index, lane in enumerate(lanes)}

    def rectangle(begin: int, finish: int, lane: str, color: str, tip: str,
                  show_subpixel_tick: bool = True) -> str:
        x = left + chart_width * (max(begin, start) - start) / span
        actual_width = chart_width * (min(finish, end) - max(begin, start)) / span
        w = max(1, actual_width) if show_subpixel_tick else actual_width
        if finish <= start or begin >= end:
            return ""
        if w < 0.05:
            return ""
        geometry = (f"{x:.1f}", str(y_by_lane[lane] + 5), f"{w:.1f}", "18", "3")
        if not rectangles.keep(lane, color, geometry):
            return ""
        return (
            f'<rect x="{x:.1f}" y="{y_by_lane[lane] + 5}" width="{w:.1f}" height="18" '
            f'rx="3" fill="{color}"><title>{html.escape(tip)}</title></rect>'
        )

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="20" y="28" font-size="20" font-family="sans-serif" fill="#111827">'
        f'Qwen3-8B rank {rank}: CPU / GPU / communication timeline</text>',
        '<text x="20" y="49" font-size="12" font-family="sans-serif" fill="#6b7280">'
        f'Displaying measured steps {warmup}-{timeline_end_step} after {warmup} warmup steps; '
        f'all measured steps remain in CSV/summary. Copies hidden; timing unchanged. '
        f'Subpixel work is a 1px tick.</text>',
        '<rect x="14" y="57" width="1632" height="62" rx="7" fill="#f8fafc"/>',
    ]
    legend_rows = [
        (79, "主线程 / GPU 阶段", [
            ("cpu_batch_next", "取批", 190),
            ("forward", "前向", 430), ("backward", "反向", 550),
            ("optimizer", "更新", 670), ("idle", "无 CUDA 活动", 790),
        ]),
        (105, "DataLoader / NCCL", [
            ("worker_data_processing", "数据处理", 190),
            ("comm_all_gather", "AllGather", 430),
            ("comm_reduce_scatter", "ReduceScatter", 570),
            ("comm_all_reduce", "AllReduce", 730),
            ("comm_other", "Other", 860),
        ]),
    ]
    for y, heading, entries in legend_rows:
        out.append(f'<text x="25" y="{y}" font-size="12" font-family="sans-serif" '
                   f'font-weight="bold" fill="#334155">{html.escape(heading)}</text>')
        for key, label, x in entries:
            out.append(f'<rect x="{x}" y="{y-11}" width="12" height="12" rx="2" '
                       f'fill="{COLORS[key]}" stroke="#cbd5e1" stroke-width="0.3"/>')
            out.append(f'<text x="{x+18}" y="{y}" font-size="12" font-family="sans-serif" '
                       f'fill="#334155">{html.escape(label)}</text>')
    for lane in lanes:
        y = y_by_lane[lane]
        out.append(f'<text x="20" y="{y+19}" font-size="13" font-family="sans-serif" fill="#374151">{html.escape(lane)}</text>')
        out.append(f'<line x1="{left}" y1="{y+27}" x2="{left+chart_width}" y2="{y+27}" stroke="#e5e7eb"/>')
    for fraction in [0, 0.25, 0.5, 0.75, 1]:
        x = left + chart_width * fraction
        out.append(f'<line x1="{x:.1f}" y1="{grid_top}" x2="{x:.1f}" y2="{height-19}" stroke="#f3f4f6"/>')
        out.append(f'<text x="{x:.1f}" y="{height-7}" text-anchor="middle" font-size="11" '
                   f'font-family="sans-serif" fill="#6b7280">{(span / NS_PER_MS * fraction):.0f} ms</text>')
    for step in range(warmup, timeline_end_step + 1):
        boundary = start if step == warmup else max(
            event["end"] for event in all_gpu_events
            if event["step"] == step - 1 and event["category"] == "optimizer"
        )
        x = left + chart_width * (boundary - start) / span
        out.append(f'<line x1="{x:.1f}" y1="{grid_top}" x2="{x:.1f}" y2="{height-19}" '
                   'stroke="#94a3b8" stroke-dasharray="4 4"/>')
        out.append(f'<text x="{x+4:.1f}" y="{grid_top-4}" font-size="11" font-family="sans-serif" '
                   f'fill="#475569">step {step}</text>')
    for event in sorted(cpu_events, key=lambda item: item["start"]):
        phase = event["phase"]
        if phase == "cpu_h2d":
            continue  # Display-only: copy events still contribute to busy/idle accounting.
        out.append(rectangle(event["start"], event["end"], main_lane, COLORS[phase],
                             f"step {event['step']} {phase} {to_ms(event['end'] - event['start'])} ms"))
    for worker, events in sorted(worker_events.items()):
        for begin, finish in merged([
            (event["start"], event["end"]) for event in events
            if event["phase"] in ("worker_fetch", "worker_collate")
        ]):
            out.append(rectangle(begin, finish, f"CPU worker {worker}",
                                 COLORS["worker_data_processing"],
                                 f"worker {worker} 数据处理 {to_ms(finish - begin)} ms"))
    lane_for = {"h2d": "GPU 计算" if merge_h2d else "GPU H2D",
                "forward": "GPU 计算", "backward": "GPU 计算",
                "optimizer": "GPU 计算", "comm": "通信 NCCL"}
    for event in gpu_events:
        if event["category"] == "h2d":
            continue
        lane = lane_for.get(event["category"])
        if lane:
            color_key = event["category"]
            label = event["category"]
            if event["category"] == "comm":
                collective = event.get("collective") or "other"
                color_key = f"comm_{collective}"
                label = f"NCCL {collective}"
            out.append(rectangle(event["start"], event["end"], lane, COLORS[color_key],
                                 f"launch step {event['step']} {label}; visible in measured window "
                                 f"{to_ms(min(event['end'], end) - max(event['start'], start))} ms "
                                 f"(full event {to_ms(event['end'] - event['start'])} ms)"))
    busy = merged([(event["start"], event["end"]) for event in trace["gpu_events"].get(rank, [])])
    for a, b in difference([(start, end)], busy):
        out.append(rectangle(a, b, "无已记录 CUDA 活动", COLORS["idle"],
                             f"idle {to_ms(b-a)} ms", show_subpixel_tick=False))
    out.append("</svg>")
    (output_dir / f"timeline_rank{rank}.svg").write_text("\n".join(out), encoding="utf-8")
    (output_dir / f"timeline_rank{rank}_render.json").write_text(json.dumps(rectangles.report(), indent=2))


def write_summary(output_dir: Path, rows: list[dict], workers: list[dict], metadata: dict) -> None:
    fields = [
        ("Step 墙钟（GPU 更新完成到完成）", "step_gpu_wall_ms"),
        ("CPU 主线程等 batch 代理值", "cpu_batch_wait_proxy_ms"),
        ("CPU 主线程运行", "cpu_main_run_ms"),
        ("CPU CUDA 同步 API 等待", "cpu_cuda_sync_api_ms"),
        ("CPU 计算阶段非 CPU 时间", "cpu_main_non_cpu_inside_compute_ms"),
        ("GPU H2D", "gpu_h2d_ms"),
        ("GPU H2D 与计算重叠", "gpu_h2d_overlapped_compute_ms"),
        ("GPU forward", "gpu_forward_ms"),
        ("GPU backward", "gpu_backward_ms"),
        ("GPU optimizer", "gpu_optimizer_ms"),
        ("通信 NCCL GPU 活动", "comm_gpu_ms"),
        ("AllGather", "comm_allgather_ms"),
        ("forward 参数 all-gather", "comm_forward_allgather_ms"),
        ("backward 参数 all-gather", "comm_backward_allgather_ms"),
        ("ReduceScatter", "comm_gradient_reduce_scatter_ms"),
        ("AllReduce", "comm_allreduce_ms"),
        ("其他 NCCL collective", "comm_other_collectives_ms"),
        ("通信与计算重叠", "comm_overlapped_compute_ms"),
        ("通信未被计算掩盖", "comm_uncovered_compute_ms"),
        ("无已记录 CUDA 活动", "gpu_completely_idle_ms"),
        ("GPU 无 CUDA 活动且 CPU 正在取批", "gpu_idle_wait_data_ms"),
        ("GPU 等 CPU 提交（空闲区间）", "gpu_idle_wait_cpu_submit_ms"),
        ("GPU 未归因空闲", "gpu_idle_unattributed_ms"),
    ]
    lines = [
        "# Qwen3-8B 训练性能采集",
        "",
        f"- 模型：{metadata['model']}（{metadata['parameter_count']:,} 参数）",
        f"- GPU：{metadata['world_size']} 张，CUDA_VISIBLE_DEVICES={metadata['visible_gpus']}",
        f"- 训练：{metadata['optimizer']}，batch/rank={metadata['batch_size_per_rank']}，"
        f"sequence={metadata['seq_len']}，workers/rank={metadata['num_workers_per_rank']}",
        f"- 步数：总 {metadata['steps']}，预热 {metadata['warmup_steps']}，统计 {len(rows)} 个 rank-step",
        "",
        "每个指标先在同一 step 内分别计算 rank 最大值和 rank 平均值，再对计量 step 计算 P50/P95。",
        "",
        "| 指标 | Rank 最大值 P50 (ms) | Rank 最大值 P95 (ms) | Rank 平均值 P50 (ms) | Rank 平均值 P95 (ms) |",
        "|---|---:|---:|---:|---:|",
    ]
    if any(metadata.get(key) == "1" for key in
           ("nccl_p2p_disable", "nccl_shm_disable", "nccl_ib_disable")):
        lines[6:6] = [
            "",
            "**诊断警告：本次禁用了 NCCL P2P/SHM/IB 快速通道，通信耗时不代表正常集群性能。**",
        ]
    aggregate = {}
    rows_by_step = defaultdict(list)
    for row in rows:
        rows_by_step[row["step"]].append(row)
    distributed_step_ms = [
        max(float(row["step_gpu_wall_ms"]) for row in step_rows)
        for _, step_rows in sorted(rows_by_step.items())
    ]
    for label, field in fields:
        rank_max_values = [
            max(float(row[field]) for row in step_rows)
            for _, step_rows in sorted(rows_by_step.items())
        ]
        rank_mean_values = [
            statistics.fmean(float(row[field]) for row in step_rows)
            for _, step_rows in sorted(rows_by_step.items())
        ]
        aggregate[field] = {
            # Preserve the old names as aliases for critical-path values.
            "p50_ms": percentile(rank_max_values, 0.5),
            "p95_ms": percentile(rank_max_values, 0.95),
            "rank_max_p50_ms": percentile(rank_max_values, 0.5),
            "rank_max_p95_ms": percentile(rank_max_values, 0.95),
            "rank_mean_p50_ms": percentile(rank_mean_values, 0.5),
            "rank_mean_p95_ms": percentile(rank_mean_values, 0.95),
        }
        metric = aggregate[field]
        lines.append(
            f"| {label} | {metric['rank_max_p50_ms']:.3f} | {metric['rank_max_p95_ms']:.3f} | "
            f"{metric['rank_mean_p50_ms']:.3f} | {metric['rank_mean_p95_ms']:.3f} |"
        )
    total_tokens = len(distributed_step_ms) * metadata["world_size"] * metadata["batch_size_per_rank"] * metadata["seq_len"]
    tokens_per_second = total_tokens / (sum(distributed_step_ms) / 1000)
    aggregate["tokens_per_second"] = tokens_per_second
    median_step = statistics.median(distributed_step_ms)
    max_relative_deviation = (
        max(abs(value - median_step) / median_step for value in distributed_step_ms)
        if median_step > 0 else math.inf
    )
    stability = {
        "measured_steps": len(distributed_step_ms),
        "median_step_ms": median_step,
        "max_relative_deviation": max_relative_deviation,
        "threshold": 0.05,
        "status": "consistent" if len(distributed_step_ms) >= 3 and max_relative_deviation <= 0.05 else "check",
    }
    aggregate["measurement_stability"] = stability
    lines += [
        "",
        "## 计量窗口波动检查",
        "",
        f"- {len(distributed_step_ms)} 个计量 step 中，最慢 rank 的 step 墙钟中位数 "
        f"{median_step:.3f} ms；相对中位数最大偏差 {max_relative_deviation:.1%}。",
        f"- 经验阈值 ±5%：**{'通过' if stability['status'] == 'consistent' else '需复查'}**。"
        "这是计量窗口的一致性提示，不保证此前预热已充分；若波动大，请增加预热与计量步数并复测。",
    ]
    lines += [
        "",
        "## CPU 数据 worker（逐个列出，不相加为墙钟）",
        "",
        "| Rank / worker | 处理样本数 | 数据处理墙钟 (ms) | 实际 CPU 运行 (ms) | 工作内部非 CPU 时间 (ms) | 未观测到工作/待命 (ms) | 其中任务间空档 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for worker in workers:
        lines.append(
            f"| {worker['rank']} / {worker['worker']} | {worker['fetch_count']} | "
            f"{worker['data_processing_wall_ms']:.3f} | "
            f"{worker['worker_cpu_run_ms']:.3f} | {worker['inside_work_non_cpu_ms']:.3f} | "
            f"{worker['no_observed_work_ms']:.3f} | {worker['between_items_gap_ms']:.3f} |"
        )
    lines += [
        "",
        "## 口径",
        "",
        "- 各耗时可能重叠，不能纵向相加。GPU 阶段为 CUDA kernel/copy 活动区间的并集。",
        "- NCCL 各分类分别取活动区间并集；类别之间可重叠，分类直接相加可大于 NCCL 总时间。"
        "总时间取所有通信的并集；其他通信按实际事件分类，不用总时间减分类之和。",
        "- 通信未被计算掩盖 = NCCL GPU 活动减去与 forward/backward/optimizer kernel 重叠的部分；"
        "它不是网络链路的纯传输时间，也不直接等于禁用通信后的加速量。",
        "- 无已记录 CUDA 活动 = 两次 optimizer GPU 完成之间，没有被追踪到的 kernel 或 memcpy 的区间；"
        "不能据此断定硬件真正空闲。",
        "- CPU 主线程等 batch 代理值 = next(DataLoader) 墙钟减主线程 CPU 时间；包含 IPC/调度，"
        "不保证全是 DataLoader 数据不足。",
        "- GPU 无 CUDA 活动且 CPU 正在取批 = 无已记录 CUDA 活动的区间与主线程 next(DataLoader) "
        "区间的交集，只是时间重合代理值，不能单独证明 GPU 因数据处理而等待。",
        "- CPU 计算阶段非 CPU 时间 = forward/backward/optimizer 的墙钟减主线程 CPU 时间，"
        "包含 GPU/NCCL 等待和 OS 调度，不能全部认定为同步等待。",
        "- CPU CUDA 同步 API 等待来自主线程的 cudaEvent/Stream/DeviceSynchronize API 时间；"
        "它已经包含在 CPU 阶段墙钟内，不能再次相加。",
        "- worker 数据处理 = 取样与组批活动区间的并集；原始记录仍分别保留，便于定位瓶颈。",
        "- worker 的未观测工作 = 测量窗口减去已记录的数据处理区间；包含待命、任务队列等待和其他未插桩工作，"
        "不能等同于 OS 阻塞时间。任务间空档只是其中可界定的子集。",
        ("- 预热不采集模式：首步窗口从同步排空预热后的真实 cpu_step NVTX 起点开始；后续为连续 optimizer 完成边界。"
         if metadata.get('capture_after_warmup') else
         "- 第一个计入统计的 step 必须有前一个预热 step 的 GPU optimizer 完成事件作为窗口起点。"),
        "",
        "## 文件",
        "",
        "- `per_step.csv`：每个 rank/step 的完整明细。",
        "- `worker_summary.csv`：每个 CPU worker 单独的运行与等待代理值。",
        "- `timeline_rankN.svg`：同一时间轴上的 CPU、GPU、通信轨道。",
        "- `trace.nsys-rep` / `trace.sqlite`：原始 Nsight Systems 证据。",
        "",
    ]
    (output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (output_dir / "summary.json").write_text(
        json.dumps({"metadata": metadata, "metrics": aggregate}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> None:
    import metrics_bootstrap  # Locate the separately packaged shared library.
    from profiler_metrics_20261012.integration import process_node_metrics
    from profiler_metrics_20261012.postprocess import PhaseRecorder
    parser = argparse.ArgumentParser()
    parser.add_argument("--sqlite", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeline-steps", type=int, default=10)
    parser.add_argument("--publish-dir", type=Path, help="Persist numerical results before plotting; not a validation success marker")
    args = parser.parse_args()
    if args.timeline_steps < 1:
        parser.error("--timeline-steps must be positive")
    metadata = json.loads((args.output_dir / "run.json").read_text(encoding="utf-8"))
    if not metadata["profile"]:
        raise ValueError("This run did not enable --profile")
    started = time.monotonic()
    recorder = PhaseRecorder(args.output_dir)
    print("Loading Nsight SQLite trace...", flush=True)
    trace = recorder.call("load_trace", load_trace, args.sqlite)
    recorder.data['counts'] = {'ranks': len(trace['rank_pid']),
        'gpu_events': sum(map(len, trace['gpu_events'].values())),
        'sync_events': sum(map(len, trace['sync_events'].values()))}
    print(f"Trace loaded in {time.monotonic() - started:.1f}s", flush=True)
    offsets = recorder.call("clock_alignment", host_clock_alignment, trace, args.output_dir)
    warmup, steps = metadata["warmup_steps"], metadata["steps"]
    attribution_audit = {}
    for rank, events in trace["gpu_events"].items():
        ends = {step: max((e["end"] for e in events
                          if e["step"] == step and e["category"] == "optimizer"), default=0)
                for step in (warmup - 1, steps - 1)}
        from profiler_metrics_20261012.postprocess import captured_start_boundary
        initial_boundary = captured_start_boundary(trace, rank, warmup, metadata)
        begin = initial_boundary if initial_boundary is not None else ends[warmup - 1]
        finish = ends[steps - 1]
        selected = [e for e in events if e["end"] > begin and e["start"] < finish]
        missing = [e for e in selected if e["step"] is None]
        diagnostics = [e for e in selected if e["phase"] == "cpu_diagnostics"]
        attribution_audit[rank] = {
            "unassigned_count": len(missing), "unassigned_examples": missing[:32],
            "diagnostic_count": len(diagnostics), "diagnostic_examples": diagnostics[:16],
            "examples_truncated": len(missing) > 32 or len(diagnostics) > 16,
        }
    (args.output_dir / "cuda_attribution_audit.json").write_text(
        json.dumps(attribution_audit, indent=2))
    workers = recorder.call("worker_statistics", summarize_workers,
                            args.output_dir, trace, offsets, warmup, steps)
    print(f"Worker summary ready in {time.monotonic() - started:.1f}s", flush=True)
    with recorder.phase("per_step_accounting"):
        ranks = sorted(trace["rank_pid"])
        if len(ranks) > 1:
            global RANK_CONTEXT
            RANK_CONTEXT = (trace, args.output_dir, warmup, steps,
                            metadata["batch_size_per_rank"], metadata["seq_len"])
            rows = []
            try:
                with multiprocessing.get_context("fork").Pool(processes=min(8, len(ranks))) as pool:
                    for rank, rank_rows in pool.imap_unordered(summarize_one_rank, ranks):
                        rows.extend(rank_rows)
                        print(f"Per-step rank {rank} ready in {time.monotonic() - started:.1f}s", flush=True)
            finally:
                RANK_CONTEXT = None
            rows.sort(key=lambda row: (row["rank"], row["step"]))
            write_csv(args.output_dir / "per_step.csv", rows)
        else:
            rows = compute_rows(trace, args.output_dir, warmup, steps,
                                metadata["batch_size_per_rank"], metadata["seq_len"])
    print(f"Per-step summary ready in {time.monotonic() - started:.1f}s", flush=True)
    recorder.call("numeric_outputs", write_summary, args.output_dir, rows, workers, metadata)
    recorder.call("extended_metrics", process_node_metrics,
                  args.output_dir, trace, offsets, metadata, sqlite_path=args.sqlite)
    if args.publish_dir:
        from profile_completion import atomic_json, publish_small
        publish_small(args.output_dir, args.publish_dir)
        atomic_json(args.publish_dir / "statistics_ready.json", {"rank_step_rows": len(rows), "validated": False})
        print("Numerical results safely published before timelines", flush=True)
    for rank in sorted(trace["rank_pid"]):
        recorder.call(f"timeline_rank{rank}", make_svg,
                      trace, args.output_dir, rank, warmup, steps, offsets[rank], args.timeline_steps)
        print(f"Timeline rank {rank} ready in {time.monotonic() - started:.1f}s", flush=True)
    recorder.complete()
    print(f"Wrote {len(rows)} rank-step rows, {len(workers)} worker rows, and timelines to {args.output_dir}")


if __name__ == "__main__":
    main()

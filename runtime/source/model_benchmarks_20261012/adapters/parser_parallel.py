"""Bounded CPU-only rank accounting, after the profiled GPU job has exited."""
import gc
import multiprocessing
import os
from pathlib import Path
import sys

from profiler_metrics_20261012.postprocess import acyclic_interval_work, available_memory_bytes
from .legacy import training_tools

_CONTEXT = None


def _rank_rows(rank):
    if _CONTEXT is None:
        raise RuntimeError('Rank workers must inherit the CPU trace via fork')
    trace, output, warmup, total, batch = _CONTEXT
    with acyclic_interval_work():
        return training_tools().compute_rows(trace, output, warmup, total, batch, 1,
                                             ranks=[rank], write_output=False)


def compute_training_rows(trace, output, warmup, total, batch, *, workers=4, diagnostics=None):
    if not 1 <= workers <= 8:
        raise ValueError('parser workers must be between 1 and 8')
    shared = training_tools()
    ranks = sorted(trace['rank_pid'])
    if not ranks:
        raise ValueError('Empty training rank coverage')
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    count = min(workers, len(ranks), cpus) if sys.platform == 'linux' else 1
    details = {'requested_rank_workers': workers, 'multiprocessing_backend': 'sequential'}
    if count > 1:
        available = available_memory_bytes()
        rss = int(Path('/proc/self/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
        # Allow one parent-RSS of COW/private data per child and a 4-GiB reserve.
        count = max(1, min(count, max(0, available - 4 * 1024**3) // max(1, rss)))
        details.update(available_memory_bytes=available, parent_rss_before_pool=rss)
    details['actual_rank_workers'] = count
    global _CONTEXT
    if _CONTEXT is not None:
        raise RuntimeError('Nested training parser pools are not supported')
    if count == 1:
        with acyclic_interval_work():
            rows = shared.compute_rows(trace, output, warmup, total, batch, 1, write_output=False)
    else:
        details['multiprocessing_backend'] = 'fork_rank_only'
        _CONTEXT = (trace, output, warmup, total, batch)
        owned_freeze = gc.get_freeze_count() == 0
        if owned_freeze:
            gc.freeze()
        try:
            with multiprocessing.get_context('fork').Pool(count) as pool:
                rows = []
                for result in pool.imap_unordered(_rank_rows, ranks):
                    rows.extend(result)
                    print(f"[parser] rank {result[0]['rank']}: {len(result)} steps complete", flush=True)
        finally:
            _CONTEXT = None
            if owned_freeze:
                gc.unfreeze()
    if diagnostics is not None:
        diagnostics.update(details)
    rows.sort(key=lambda row: (row['rank'], row['step']))
    shared.write_csv(output / 'per_step.csv', rows)
    return rows

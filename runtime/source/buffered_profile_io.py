"""Bounded, end-of-window statistics IO shared by standalone benchmark bundles.

Workers use one single-writer shared-memory segment each. The parent stops and
joins loaders before reading it, so even completed prefetched/unconsumed batches
are retained. No worker files, Manager server, or per-event queue is used.
SIGKILL/OOM/host loss cannot be recovered; ordinary exceptions flush partial data.
"""
from __future__ import annotations
import ctypes
import functools
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile

CONTRACT = "end_of_window_shared_worker_buffer_v1"
CAPACITY = 4096
PHASES = {"worker_fetch": 1, "worker_collate": 2}
_sessions = None


class WorkerEventBuffer:
    def __init__(self, num_workers, capacity=CAPACITY, *, sample_ids_per_event=1):
        self.num_workers, self.capacity = int(num_workers), int(capacity)
        self.capture_gate = mp.RawValue(ctypes.c_bool, True)
        # Match the actual loader batch, rather than imposing a profiler BS cap.
        self.sample_ids_per_event = int(sample_ids_per_event)
        self.width = 8 + self.sample_ids_per_event
        if self.num_workers < 0 or self.capacity < 1:
            raise ValueError("Invalid worker buffer size")
        self.counts = mp.RawArray(ctypes.c_int64, self.num_workers + 1)
        self.records = mp.RawArray(ctypes.c_int64, (self.num_workers + 1)*self.capacity*self.width)

    def append(self, event):
        worker = int(event["worker"])
        slot = worker + 1
        if not 0 <= slot <= self.num_workers:
            raise ValueError("Unknown DataLoader worker")
        ids = list(event.get("sample_ids", [event["sample_id"]]))
        count = self.counts[slot]
        if count >= self.capacity:
            raise BufferError("Profile worker buffer full; increase capacity, never silently drop events")
        base = (slot*self.capacity + count)*self.width
        values = [PHASES[event["phase"]], event["rank"], worker, event["start_ns"],
                  event["end_ns"], event["thread_cpu_ns"], int("sample_ids" in event), len(ids)]
        self.records[base:base+self.width] = (
            values + ids + [0]*(self.sample_ids_per_event-len(ids)))
        # Publish only after the entire record is written. Parent reads after join.
        self.counts[slot] = count + 1

    def events(self):
        for slot, count in enumerate(self.counts):
            for index in range(count):
                base = (slot*self.capacity + index)*self.width
                phase, rank, worker, start, end, cpu, has_ids, n = self.records[base:base+8]
                ids = list(self.records[base+8:base+8+n])
                row = dict(rank=rank, worker=worker, phase={1:"worker_fetch",2:"worker_collate"}[phase],
                           start_ns=start, end_ns=end, thread_cpu_ns=cpu, sample_id=ids[0])
                if has_ids:
                    row["sample_ids"] = ids
                yield row


def atomic_write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite profile records: {path}")
    fd, name = tempfile.mkstemp(prefix="."+path.name+".", suffix=".partial", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",",":"))+"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    except BaseException:
        # Preserve the temporary file as recovery evidence on IO errors.
        raise


class Session:
    def __init__(self, root, rank, workers, enabled, sample_ids_per_event):
        self.root, self.rank = Path(root).resolve(), int(rank)
        self.worker_buffer = (WorkerEventBuffer(workers, sample_ids_per_event=sample_ids_per_event)
                              if enabled else None)
        self.rows, self.loaders, self.progress = {}, [], []
        self.iterators, self.event_lists = [], []
        self.row_count = 0

    def append(self, path, row):
        path = Path(path).resolve()
        if path.parent != self.root:
            raise ValueError("Profile record escaped its run directory")
        if self.row_count >= 100000:
            raise BufferError("Profile parent record buffer full")
        self.rows.setdefault(path, []).append(row)
        self.row_count += 1

    def close(self, complete):
        candidates = self.iterators + [getattr(loader, "_iterator", None) for loader in self.loaders]
        seen = set()
        for iterator in candidates:
            if iterator is not None and id(iterator) not in seen:
                seen.add(id(iterator))
                shutdown = getattr(iterator, "_shutdown_workers", None)
                if shutdown is not None:
                    shutdown()
        for events in self.event_lists:
            for event in events:
                self.append(self.root/f"main_r{self.rank}.jsonl", event)
        # Persistent benchmark loaders retain their iterator. For nonpersistent
        # loaders the consumed iterator is explicitly registered as well.
        if self.worker_buffer is not None:
            for event in self.worker_buffer.events():
                self.append(self.root/f"worker_r{self.rank}_w{event['worker']}.jsonl", event)
        for path, rows in self.rows.items():
            atomic_write(path, rows)
        atomic_write(self.root/f"profile_io_r{self.rank}.jsonl", [dict(
            contract=CONTRACT, complete=complete, rank=self.rank,
            record_count=self.row_count, worker_records_include_unconsumed_prefetch=True,
            worker_capacity=CAPACITY, hard_kill_loses_buffer=True)])
        for message in self.progress:
            print(message, flush=True)


def configure_profile_io(root, rank, num_workers, enabled, *, sample_ids_per_event=1):
    if _sessions is None:
        if enabled:
            raise RuntimeError("Profiled loader requires a buffered_main lifecycle")
        return None
    key = (str(Path(root).resolve()), int(rank))
    if key not in _sessions:
        _sessions[key] = Session(root, rank, num_workers, enabled, sample_ids_per_event)
    session = _sessions[key]
    if enabled and (session.worker_buffer is None or session.worker_buffer.num_workers != num_workers):
        raise ValueError("Inconsistent worker buffer configuration")
    return session.worker_buffer


def register_loader(root, rank, loader):
    if _sessions is not None:
        _sessions[(str(Path(root).resolve()), int(rank))].loaders.append(loader)


def profile_iterator(loader):
    iterator = iter(loader)
    if _sessions is not None:
        for session in _sessions.values():
            if any(existing is loader for existing in session.loaders):
                session.iterators.append(iterator)
    return iterator


def register_events(root, rank, events):
    session = _sessions[(str(Path(root).resolve()), int(rank))]
    if len(session.event_lists) >= 10000:
        raise BufferError("Too many profiling event lists")
    session.event_lists.append(events)


def write_jsonl(path, row):
    if _sessions is None:
        raise RuntimeError("Statistics must be recorded inside buffered_main")
    root = str(Path(path).resolve().parent)
    matching = [s for (r, _), s in _sessions.items() if r == root]
    if len(matching) != 1:
        raise ValueError("No unique statistics session")
    matching[0].append(path, row)


def defer_progress(root, rank, message):
    session = _sessions[(str(Path(root).resolve()), int(rank))]
    if len(session.progress) >= 10000:
        raise BufferError("Progress buffer full")
    session.progress.append(message)


def buffered_main(function):
    @functools.wraps(function)
    def run(*args, **kwargs):
        global _sessions
        if _sessions is not None:
            raise RuntimeError("Nested buffered profiling runs are unsupported")
        _sessions = {}
        complete = False
        try:
            result = function(*args, **kwargs)
            complete = True
            return result
        finally:
            active_error = sys.exc_info()[1]
            first_error = None
            try:
                for session in _sessions.values():
                    try:
                        session.close(complete)
                    except BaseException as error:
                        print(f"ERROR saving buffered profile: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
                        if first_error is None:
                            first_error = error
            finally:
                _sessions = None
            if first_error is not None and active_error is None:
                raise first_error
    return run

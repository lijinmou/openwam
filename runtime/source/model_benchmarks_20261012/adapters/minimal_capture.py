"""Small CUPTI allowlist backend; reuse the existing runner and metric parser."""
import ctypes
import json
import os
from pathlib import Path
import sqlite3
import struct
import subprocess

RECORD = struct.Struct('<QQIIIIII')


def build_library(target, cuda_root=Path('/usr/local/cuda-13.0')):
    target = Path(target)
    if target.exists():
        raise FileExistsError(target)
    source = Path(__file__).with_suffix('.py').with_name('minimal_cupti.cpp')
    cupti = Path(cuda_root)/'extras/CUPTI'
    subprocess.run(['g++', '-O2', '-std=c++17', '-fPIC', '-shared', '-pthread',
        '-I'+str(cupti/'include'), '-I'+str(Path(cuda_root)/'include'), str(source),
        '-L'+str(cupti/'lib64'), '-Wl,-rpath,'+str(cupti/'lib64'), '-lcupti', '-o', str(target)], check=True)
    return target


class MinimalCapture:
    def __init__(self, output, rank):
        self.prefix = Path(output)/f'minimal_r{rank}'
        library = os.environ.get('NEW_MODEL_MINIMAL_CUPTI_LIBRARY')
        if not library:
            raise ValueError('Minimal collector requires its prebuilt per-deployment library')
        self.library = ctypes.CDLL(library)
        self.library.minimal_start.restype = ctypes.c_int
        self.library.minimal_finish.argtypes = [ctypes.c_char_p]
        self.library.minimal_finish.restype = ctypes.c_int

    def start(self):
        result = self.library.minimal_start()
        if result:
            raise RuntimeError(f'minimal CUPTI start failed: {result}')

    def stop(self):
        result = self.library.minimal_finish(os.fsencode(self.prefix))
        if result:
            raise RuntimeError(f'minimal CUPTI finish failed: {result}; evidence={self.prefix}')


def read_names(path):
    names = []
    with path.open('rb') as stream:
        while length := stream.read(4):
            if len(length) != 4:
                raise ValueError('Truncated name length')
            size = struct.unpack('<I', length)[0]
            raw = stream.read(size)
            if len(raw) != size:
                raise ValueError('Truncated name')
            names.append(raw.decode())
    return names


def export_sqlite(output, target, ranks=8):
    """Only schema adaptation: original GPU accounting/plots stay unchanged.

    HOST_PHASE_EVENTS are real buffered host spans, not invented NVTX captures.
    CUPTI's registered clock is CLOCK_MONOTONIC, the same as perf_counter_ns.
    """
    output, target = Path(output), Path(target)
    if target.exists():
        raise FileExistsError(target)
    db = sqlite3.connect(target)
    db.executescript('''
      CREATE TABLE StringIds(id INTEGER PRIMARY KEY,value TEXT);
      CREATE TABLE HOST_PHASE_EVENTS(start INTEGER,end INTEGER,text TEXT,globalTid INTEGER);
      CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER,end INTEGER,globalTid INTEGER,correlationId INTEGER,nameId INTEGER);
      CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,globalPid INTEGER,correlationId INTEGER,shortName INTEGER,deviceId INTEGER);
      CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start INTEGER,end INTEGER,globalPid INTEGER,correlationId INTEGER,copyKind INTEGER,deviceId INTEGER);
      CREATE TABLE MINIMAL_COLLECTOR_METADATA(rank INTEGER,status TEXT);
    ''')
    next_name = 0
    counts = dict(apis=0, kernels=0, copies=0, host_phases=0)
    rank_ids = range(ranks) if isinstance(ranks, int) else list(ranks)
    for rank in rank_ids:
        prefix = output/f'minimal_r{rank}'
        status = json.loads(prefix.with_suffix('.status.json').read_text())
        if status['dropped'] or status['invalid'] or status['error_code'] or status['clock'] != 'CLOCK_MONOTONIC':
            raise ValueError(f'Incomplete collector {rank}: {status}')
        pid = status['pid']
        if not 0 < pid < 1 << 24:
            raise ValueError('PID exceeds existing parser packing contract')
        packed_pid = pid << 24
        names = read_names(prefix.with_suffix('.names'))
        db.executemany('INSERT INTO StringIds VALUES(?,?)', enumerate(names, next_name))
        buffers = [[], [], []]
        observed = 0
        api_count = kernel_count = 0
        with prefix.with_suffix('.bin').open('rb') as stream:
            while block := stream.read(RECORD.size*32768):
                if len(block) % RECORD.size:
                    raise ValueError('Truncated CUPTI record')
                for start, end, kind, tid, correlation, device, name, copy in RECORD.iter_unpack(block):
                    observed += 1
                    if not start or end < start:
                        raise ValueError('Invalid activity timestamps')
                    if kind == 1:
                        buffers[0].append((start,end,packed_pid|tid,correlation,next_name+name))
                        counts['apis'] += 1
                        api_count += 1
                    elif kind == 2:
                        buffers[1].append((start,end,packed_pid,correlation,next_name+name,device))
                        counts['kernels'] += 1
                        kernel_count += 1
                    elif kind == 3:
                        buffers[2].append((start,end,packed_pid,correlation,copy,device))
                        counts['copies'] += 1
                    else:
                        raise ValueError('Unexpected collected kind')
                for table, rows in zip(('RUNTIME','KERNEL','MEMCPY'), buffers):
                    if rows:
                        db.executemany(f'INSERT INTO CUPTI_ACTIVITY_KIND_{table} VALUES({",".join("?" for _ in rows[0])})', rows)
                        rows.clear()
        if observed != status['records']:
            raise ValueError('CUPTI file count differs from collector status')
        if not api_count or not kernel_count:
            raise ValueError(f'rank{rank}: missing attribution API or kernel records; never infer GPU phases from timestamps alone')
        next_name += len(names)
        # Worker statistics already read their unchanged buffered JSON directly;
        # no redundant worker NVTX/activity records are needed by the parser.
        for path in [output/f'main_r{rank}.jsonl']:
            for line in path.read_text().splitlines():
                event = json.loads(line)
                label = f'qprof|r{rank}|s{event["step"]}|{event["phase"]}'
                tid, event_pid = pid, pid
                db.execute('INSERT INTO HOST_PHASE_EVENTS VALUES(?,?,?,?)',
                    (event['start_ns'],event['end_ns'],label,(event_pid << 24)|tid))
                counts['host_phases'] += 1
        db.execute('INSERT INTO MINIMAL_COLLECTOR_METADATA VALUES(?,?)', (rank,json.dumps(status)))
    db.commit()
    db.close()
    (output/'minimal_collection.json').write_text(json.dumps(dict(
        collector='CUPTI_activity_API_allowlist', counts=counts,
        clock='CLOCK_MONOTONIC', host_phase_source='direct_buffered_host_measurements_not_NVTX',
        GPU_activity='all_concurrent_kernels_and_copies_in_measured_window',
        unused_API_and_library_NVTX='not_collected', lost_records=0), indent=2))
    return counts

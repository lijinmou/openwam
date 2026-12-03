"""Bounded CPU startup rendezvous, outside all measured work.

Large CPU checkpoint reconstruction must not consume the NCCL collective
timeout of an already-ready rank. Keep NCCL's timeout unchanged; wait via
Gloo, recording the exact last stage and rank. Never synchronize per step.
"""
from datetime import timedelta
import json
from pathlib import Path
import time


class StartupCoordinator:
    def __init__(self, distributed, output, rank, *, timeout_seconds=3600):
        self.dist, self.output, self.rank = distributed, Path(output), rank
        self.timeout = timedelta(seconds=timeout_seconds)
        self.group = distributed.new_group(backend='gloo', timeout=self.timeout)
        self.started = time.monotonic()
        self.mark('cpu_startup_group_ready')

    def mark(self, stage):
        record = {'rank': self.rank, 'stage': stage, 'timestamp': time.time(),
                  'elapsed_seconds': time.monotonic()-self.started}
        path = self.output/f'startup_r{self.rank}.jsonl'
        with path.open('a') as stream:
            stream.write(json.dumps(record)+'\n')
        print('STARTUP '+json.dumps(record), flush=True)

    def ready(self, stage, identity=None):
        self.mark(stage+'_waiting_for_peers')
        self.dist.monitored_barrier(group=self.group, timeout=self.timeout,
                                    wait_all_ranks=True)
        if identity is not None:
            identities = [None] * self.dist.get_world_size(group=self.group)
            self.dist.all_gather_object(identities, identity, group=self.group)
            if any(item != identity for item in identities):
                raise ValueError('Startup parameter/config identity differs between ranks')
        self.mark(stage+'_all_ranks_ready')

    def close(self):
        self.dist.destroy_process_group(self.group)
        self.mark('startup_complete')


def stop_capture(profiler, coordinator):
    """Do not enqueue CUDA/NCCL audit/replay work during another rank's flush.

cudaProfilerStop can block one rank for report flush while other ranks return
immediately. A CPU-only rendezvous closes this gap without extending NCCL's
training timeout, inserting measured-step barriers, or changing counters.
"""
    coordinator.mark('nsight_stop_enter')
    profiler.stop()
    coordinator.mark('nsight_stop_returned')
    coordinator.ready('nsight_stopped')

"""Return actual physical UUIDs, including MUSA properties without a uuid field."""
from functools import lru_cache
from pathlib import Path
import json
import os

@lru_cache(None)
def device_uuid(local=None):
    index = int(os.environ.get('LOCAL_RANK', 0)) if local is None else int(local)
    if os.environ.get('MATCHED_BACKEND') == 'musa':
        p = Path(os.environ['ZERO_REPRO_GPU_IDENTITIES'])
        return json.loads(p.read_text())[str(index)]
    import torch
    return str(torch.cuda.get_device_properties(index).uuid)


def build_device_record(rank, sampling_rank, local_rank):
    """Keep physical identity independent of downstream CUDA compatibility patches."""
    import torch
    backend = torch.musa if os.environ.get('MATCHED_BACKEND') == 'musa' else torch.cuda
    props = backend.get_device_properties(local_rank)
    return {'rank': rank, 'sampling_rank': sampling_rank,
            'gpu_name': backend.get_device_name(local_rank),
            'gpu_uuid': device_uuid(local_rank),
            'total_memory_bytes': props.total_memory}
